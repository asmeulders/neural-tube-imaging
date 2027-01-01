import numpy as np
import napari
from pathlib import Path

from tifffile import imread, imwrite
from re import split

from utils.image_utils import get_imgs

project_dir = Path(__file__).parent.parent

def main():
    paints_dir = project_dir / "data" / "cell_paints"
    paints = get_imgs(paints_dir, ".tif", keep_list=True)
    print(len(paints))

    image_dir = project_dir / "data" / "neural_tube_data" / "clean"
    images = get_imgs(image_dir, ".tif")

    viewer = napari.Viewer()
    viewer.add_image(images, name="image")
    viewer.add_labels(paints[0], name="label 0")
    viewer.add_labels(paints[1], name="label 1")
    viewer.add_labels(paints[2], name="label 2")
    napari.run()

    # for j, p in enumerate(list(paints_dir.iterdir())):
    #     index = int(split("_", p.stem)[-1]) - 1
    #     imwrite(paints_dir / f"rf_labels_{index}.tif", paints_arr[j])

if __name__ == "__main__":
    main()