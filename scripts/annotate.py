import napari
import numpy as np
import skimage as ski
from pathlib import Path
import random

from skimage.io import imread


project_dir = Path(__file__).parent.parent

def load_(patch_path):
    if patch_path.exists():
        patch = ski.io.imread(patch_path)
        return patch
    else:
        return None
    
def annotate(im_path, label_path, save_path=None):
    image = imread(im_path)
    label = imread(label_path) if label_path.is_file() else Path.touch(label_path)
    if label is None:
        label = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint16)

    if image is not None:
        viewer = napari.Viewer()
        image_layer = viewer.add_image(image, name=f"{im_path.stem}")
        label_layer = viewer.add_labels(label)
        label_layer.brush_size = 4
        label_layer.mode = "paint"
        label_layer.preserve_labels = True
        napari.run()

    if save_path is None:
        ski.io.imsave(label_path, label_layer.data, check_contrast=False)
    else:
        ski.io.imsave(save_path, label_layer.data, check_contrast=False)

def main():
    mode = "train"
    num_images = 4

    data_dir = project_dir / "data" / "neural_tube_data"
    image_dir = data_dir / "clean"
    label_dir = data_dir / f"{mode}_label_full/"

    random.seed(0)
    image_paths = random.choices([im for im in Path.glob(image_dir, "*.tif")], k=num_images)
    for im_path in image_paths:
        label_path = label_dir / (im_path.stem + "_label.tif")
        Path.mkdir(label_dir, exist_ok=True)
        annotate(im_path, label_path)

if __name__ == "__main__":
    main()