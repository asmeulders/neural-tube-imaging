from cellpose import models, io
import numpy as np
import napari
from pathlib import Path

from utils.image_utils import get_imgs

project_dir = Path(__file__).parent.parent.parent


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
        cellprob_threshold=0.0,
        flow_threshold=0.4,
    )

    return masks


# warnings.filterwarnings("ignore")

custom_model_dir = project_dir / "models"
model_name = "neuraltube_800epochs_3labeled"
image_dir = project_dir / "data"/ "neural_tube_data" / "clean"

useGPU = True
view_napari = True

def main():
    inference = []
    images = get_imgs(image_dir, ".tif")

    for i, im in enumerate(images):
        print(f"Running {model_name} model on frame {i}")
        masks = run_cellpose_model(
            im=im,
            useGPU=useGPU,
            model_name=model_name,
            custom_model_dir=custom_model_dir,
        )

        inference.append(masks)

    inference = np.asarray(inference)
    if view_napari:
        napari_multiview(images, inference)

if __name__ == "__main__":
    main()