import napari
import numpy as np
import skimage as ski
from pathlib import Path


def load_patch(patch_path):
    if patch_path.exists():
        patch = ski.io.imread(patch_path)
        return patch
    else:
        return None


def parse_name(filepath):
    fn = filepath.stem
    sample_name = fn.split("-x")[0]
    xcoord = fn.split("-x")[1].split("-")[0].split(":")
    ycoord = fn.split("-y")[1].split(".")[0].split(":")
    xcoords = [int(x) for x in xcoord]
    ycoords = [int(y) for y in ycoord]
    square = np.array(
        [
            np.array([xcoords[0], ycoords[0]]),
            np.array([xcoords[0], ycoords[1]]),
            np.array([xcoords[1], ycoords[1]]),
            np.array([xcoords[1], ycoords[0]]),
        ]
    )
    return sample_name, square


def get_square(patch_path, patch=None):
    sample_name, square = parse_name(patch_path)
    im_dir = project_dir / "data" / "neural_tube_data" / "clean"
    im_path = im_dir / sample_name
    im = ski.io.imread(im_path)
    return (im, square)


def show_squares(im, squares, patches=None):
    viewer = napari.Viewer()
    viewer.add_image(im)

    viewer.add_shapes(
        squares,
        face_color="blue",
        edge_color="green",
        name="bounding box",
        edge_width=3,
    )

    if patches is not None:
        for patch in patches:
            viewer.add_image(patch, translate=[square[0][0], square[0][1]])

    napari.run()


def annotate_patch(patch_path, patch_label_path, save_path=None):
    patch = load_patch(patch_path)
    label = load_patch(patch_label_path)
    if label is None:
        label = np.zeros((patch.shape[0], patch.shape[1]), dtype=np.uint16)

    if patch is not None:
        viewer = napari.Viewer()
        patch_layer = viewer.add_image(patch)
        label_layer = viewer.add_labels(label)
        label_layer.brush_size = 4
        label_layer.mode = "paint"
        label_layer.preserve_labels = True
        napari.run()

    if save_path is None:
        ski.io.imsave(patch_label_path, label_layer.data, check_contrast=False)
    else:
        ski.io.imsave(save_path, label_layer.data, check_contrast=False)




project_dir = Path(__file__).parent.parent

def main():
    mode = "train"
    sample = "membrane_5"  # CHANGE THIS
    annotate = True  # CHANGE THIS

    data_dir = project_dir / "data" / "neural_tube_data"
    patch_dir = data_dir / f"{mode}_patch/"
    patch_label_dir = data_dir / f"{mode}_label/"

    squares = []
    for patch_name in patch_dir.iterdir():
        if patch_name.stem.startswith(sample):
            patch_label_path = patch_label_dir / (patch_name.stem + "_label.png")
            patch = load_patch(patch_name)
            im, square = get_square(patch_name)
            squares.append(square)
            if annotate:
                Path.mkdir(patch_label_dir, exist_ok=True)
                annotate_patch(patch_name, patch_label_path)
    # For quality control:
    if not annotate:
        show_squares(im, squares)


if __name__ == "__main__":
    main()