import skimage as ski
import numpy as np
from pathlib import Path
import napari

from random import randint
from tifffile import imread
from re import split

def generate_random_patch(image, labels, patch_size, no_overlap=True):
    """Can add in something about only being in the right spot but that's extra"""
    while no_overlap:
        x = randint(0, image.shape[1] - patch_size)
        y = randint(0, image.shape[0] - patch_size)
        if len(image.shape) == 3:
            ind = np.s_[y : y + patch_size, x : x + patch_size, :]
        elif len(image.shape) == 2:
            ind = np.s_[y : y + patch_size, x : x + patch_size]
        # (nrows, ncols, channels) = image.shape
        ind_label = np.s_[y : y + patch_size, x : x + patch_size]
        if not np.any(labels[ind_label]):
            no_overlap = False
    labels[ind_label] = 1
    return image[ind], ind


def create_random_patch(im_path, patch_labels, patch_size=256):
    im = ski.io.imread(im_path)
    patch, ind = generate_random_patch(im, patch_labels, patch_size)
    idx_string = (
        f"-x{ind[0].start}:{ind[0].stop}-y{ind[1].start}:{ind[1].stop}"
    )
    return patch, idx_string


def save_patch(patch, sample_name, patch_dir, idx_string):
    patch_path = Path(patch_dir, sample_name + idx_string + ".tif")
    if not Path.exists(patch_path):
        ski.io.imsave(patch_path, patch, check_contrast=False)


def get_time(path: Path) -> int:
    num_str = split("_", path.stem)[-1]
    if not num_str.isdigit():
        raise TypeError(f"Wrong key type, expected digit: {num_str}")
    return int(num_str)


def main():
    project_dir = Path(__file__).parent.parent
    data_dir = project_dir / "data" / "neural_tube_data" / "clean"
    patch_dir = project_dir / "data" / "neural_tube_data" / "train_patch/"
    # choose = 2
    n = 3
    patch_size = 96

    paths = list(im for im in data_dir.glob("*.tif") if im.is_file())
    paths = sorted(paths, key=get_time)
    images = np.asarray([imread(p) for p in paths])
    

    viewer = napari.Viewer()
    viewer.add_image(images, name="images")

    @viewer.bind_key("g")
    def generate(viewer):
        # Delete all existing files
        for p in patch_dir.iterdir():
            print(f"Deleting file: {p.name}")
            p.unlink()

        patches = np.zeros(images.shape, dtype=np.uint16)
        for t, im_name in enumerate(paths):
            im_path = Path(data_dir, im_name)
            sample_name = im_name.name
            for _ in range(n):
                patch, idx_string = create_random_patch(
                    im_path, patches[t], patch_size=patch_size
                )
                save_patch(patch, sample_name, patch_dir, idx_string)
                
        if "patches" in viewer.layers:
            viewer.layers["patches"].data = np.asarray(patches)
        else:
            viewer.add_labels(np.asarray(patches), name="patches")

    napari.run()
        
        

if __name__ == "__main__":
    main()