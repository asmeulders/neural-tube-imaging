import numpy as np
import napari
from pathlib import Path

from tifffile import imread, imwrite
from re import split

project_dir = Path(__file__).parent.parent

def get_time(path: Path) -> int:
    num_str = split("_", path.stem)[-1]
    if not num_str.isdigit():
        raise TypeError(f"Wrong key type, expected digit: {num_str}")
    return int(num_str)

def main():
    paints_dir = project_dir / "cell_paints"
    paint = imread(list(paints_dir.iterdir()))

    image_dir = project_dir / "data" / "neural_tube_data" / "clean"
    paths = list(im for im in image_dir.glob("*.tif") if im.is_file())
    paths = sorted(paths, key=get_time)
    images = np.asarray([imread(im) for im in paths])

    viewer = napari.Viewer()
    viewer.add_image(images, name="image")
    viewer.add_labels(paint[0], name="label 0")
    viewer.add_labels(paint[1], name="label 1")
    viewer.add_labels(paint[2], name="label 2")
    napari.run()

    # for j, p in enumerate(list(paints_dir.iterdir())):
    #     index = int(split("_", p.stem)[-1]) - 1
    #     imwrite(paints_dir / f"rf_labels_{index}.tif", paints_arr[j])

if __name__ == "__main__":
    main()