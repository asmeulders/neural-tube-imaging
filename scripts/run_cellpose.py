from cellpose import models, io
import numpy as np
import napari
import warnings
from pathlib import Path

from re import split

project_dir = Path(__file__).parent.parent


def napari_multiview(images, labels):
    """
    View an image and its label in napari.
    """
    viewer = napari.Viewer()
    viewer.add_image(images)
    viewer.add_labels(labels)
    napari.run()


def run_cellpose_model(
    im, useGPU=True, model_name=None, custom_model_dir=Path(project_dir, "models")
):
    if (model_name is not None) and (model_name != "cyto3"):
        model_path = custom_model_dir / model_name
        model = models.CellposeModel(
            gpu=useGPU,
            pretrained_model=model_path,
        )
    else:
        model = models.CellposeModel(gpu=useGPU, model_type="cyto3")

    masks, flow, style = model.eval(
        im,
        diameter=None,
        channels=[0, 0],
        cellprob_threshold=0.0,
        flow_threshold=0.4,
    )

    return masks


def get_time(path: Path) -> int:
    num_str = split("_", path.stem)[-1]
    if not num_str.isdigit():
        raise TypeError(f"Wrong key type, expected digit: {num_str}")
    return int(num_str)


# warnings.filterwarnings("ignore")


custom_model_dir = project_dir / "models"
model_name = "neuraltube_100epochs_2labeled"
image_dir = project_dir / "data"/ "neural_tube_data" / "clean"


n = 0
image_paths = list(im for im in image_dir.glob("*.tif") if im.is_file())
image_paths = sorted(image_paths, key=get_time)

useGPU = True
view_napari = True

def main():
    # model_path = custom_model_dir / model_name
    inference = []
    images = []

    for enum, image_path in enumerate(image_paths):
        print(f"Running {model_name} model on: {image_path}")
        im = io.imread(image_path)
        images.append(im)
        masks = run_cellpose_model(
            im=im,
            useGPU=useGPU,
            model_name=model_name,
            custom_model_dir=custom_model_dir,
        )

        inference.append(masks)

    images = np.asarray(images)
    inference = np.asarray(inference)
    if view_napari:
        napari_multiview(images, inference)

if __name__ == "__main__":
    main()