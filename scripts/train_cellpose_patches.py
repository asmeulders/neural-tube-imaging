from cellpose import models, io, train
import logging
from pathlib import Path

from torch.utils.checkpoint import checkpoint
from re import sub

logging.basicConfig(level=logging.INFO)

project_dir = Path(__file__).parent.parent

patch_dir = project_dir / "data" / "neural_tube_data" / "train_patch"
label_dir = project_dir / "data" / "neural_tube_data" /"train_label"
model_path = project_dir / "models"
patches = []
labels = []
print("Loading patches and labels for training")


def read_matching_images(patch_name, label_name):
    patch_path = patch_dir / patch_name
    label_path = label_dir / label_name
    patch = io.imread(patch_path)
    label = io.imread(label_path)
    return patch, label

def main():
    for label_name in Path.glob(label_dir, "*_label*"):
        patch_name = sub("_label", "", label_name.stem) + ".tif"
        patch, label = read_matching_images(patch_name, label_name)
        print(f"Reading {patch_name} matched to {label_name}")
        patches.append(patch)
        labels.append(label)

    model = models.CellposeModel(gpu=True, model_type="cyto3")

    # fix for running out of memory
    for blk in model.net.encoder.blocks:
        blk.forward = lambda x, f=blk.forward: checkpoint(f, x, use_reentrant=False)

    n = 100
    Path.mkdir(project_dir / "models", exist_ok=True)
    model_path = train.train_seg(
        model.net,
        train_data=patches,
        train_labels=labels,
        n_epochs=n,
        model_name=f"neuraltube_{n}epochs_{len(labels)}patches",
    )

if __name__ == "__main__":
    main()