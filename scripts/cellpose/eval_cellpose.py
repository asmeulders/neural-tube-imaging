import cellpose
from pathlib import Path
import napari
import numpy as np
from cellpose import models, metrics

from tifffile import imread
from skimage.io import imsave
from re import split, sub

def get_testing_data(data_dir, label_dir):
    label_paths = list(im for im in label_dir.glob("*.tif") if im.is_file())

    labels = []; images = []
    for l in label_paths:
        index_str = split("_", sub("_label", "", l.stem))[-1]
        index = int(index_str) if index_str.isdigit() else None
        if index == None:
            raise TypeError(f"Expected digit: {index_str}")

        data_paths = list(data_dir.glob(f"*_{index}.tif"))
        assert len(data_paths) == 1, f"There are {len(data_paths)} matching index {index}"

        images.append(imread(data_paths[0]))
        labels.append(imread(l))

    images = np.squeeze(np.asarray(images)) # squeeze because only one test labels image
    labels = np.squeeze(np.asarray(labels))
    return images, labels

project_dir = Path(__file__).parent.parent.parent

custom_model_dir = project_dir / "models"
model_name = "neuraltube_800epochs_3labeled"
image_dir = project_dir / "data"/ "neural_tube_data" / "clean"
label_dir = project_dir / "data" / "neural_tube_data" / "test_label_full"
eval_dir = project_dir / "data" / "neural_tube_data" / "pred_label"

useGPU = True
view_napari = True

def main():
    images, labels = get_testing_data(image_dir, label_dir)

    model_path = custom_model_dir / model_name
    model = models.CellposeModel(
        gpu=useGPU,
        pretrained_model=model_path,
    )

    masks = model.eval(
        images,
        diameter=None,
        cellprob_threshold=0.0,
        flow_threshold=0.4 # defaults
    )[0]

    imsave(eval_dir / "membrane_26_pred.tif", masks)

    ap = metrics.average_precision(labels, masks)[0]
    print(f"average precision at iou threshold 0.5 = {ap[0]}")

    viewer = napari.Viewer()
    viewer.add_image(images, name="images")
    viewer.add_labels(labels, name="ground truth")
    viewer.add_labels(masks, name="predictions")
    napari.run()
    

if __name__ == "__main__":
    main()