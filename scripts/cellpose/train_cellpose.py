from cellpose import models, io, train
import logging
from pathlib import Path

from torch.utils.checkpoint import checkpoint
from re import sub

logging.basicConfig(level=logging.INFO)

project_dir = Path(__file__).parent.parent

image_dir = project_dir / "data" / "neural_tube_data" / "clean"
label_dir = project_dir / "data" / "neural_tube_data" /"train_label_full"
model_path = project_dir / "models"
images = []
labels = []
print("Loading images and labels for training")


def read_matching_images(image_name, label_name):
    image_path = image_dir / image_name
    label_path = label_dir / label_name
    image = io.imread(image_path)
    label = io.imread(label_path)
    return image, label

def main():
    for label_name in Path.glob(label_dir, "*_label*"):
        image_name = sub("_label", "", label_name.stem) + ".tif"
        image, label = read_matching_images(image_name, label_name)
        print(f"Reading {image_name} matched to {label_name}")
        images.append(image)
        labels.append(label)

    model = models.CellposeModel(gpu=True, model_type="cyto3")

    # fix for running out of memory
    for blk in model.net.encoder.blocks:
        blk.forward = lambda x, f=blk.forward: checkpoint(f, x, use_reentrant=False)

    n = 800
    Path.mkdir(project_dir / "models", exist_ok=True)
    model_path = train.train_seg(
        model.net,
        train_data=images,
        train_labels=labels,
        n_epochs=n,
        model_name=f"neuraltube_{n}epochs_{len(labels)}labeled",
    )

if __name__ == "__main__":
    main()