from pathlib import Path
import numpy as np
import napari
import sys

from skimage.exposure import rescale_intensity
from skimage.io import imsave

from neural_tube.classical import watershed
from utils.image_utils import get_imgs

def main():
    args = sys.argv[1:]
    
    save = display = False
    if "-s" in args:
        save = True
    if "-d" in args:
        display = True

    project_dir = Path(__file__).resolve().parent.parent

    # load denoised data
    data_dir = project_dir / "data" / "neural_tube_data" / "clean"
    data = get_imgs(data_dir, ".tif")

    # rescale data so outliers don't impact watershed
    # may need to split up for longer videos
    lo, hi = np.percentile(data, (1, 99.5))
    rescaled_data  = rescale_intensity(data, in_range=(lo, hi))

    # run watershed on all frames in time-lapse
    labels = []
    for frame in rescaled_data:
        frame_label = watershed(frame)
        labels.append(frame_label)

    labels = np.stack(labels)

    if save:
        imsave(Path(project_dir, "data", "neural_tube_data", "watershed_labels.tif"), labels)

    if display:
        viewer = napari.Viewer()
        viewer.add_image(data, name="images")
        viewer.add_labels(labels, name="cell labels")
        napari.run()


if __name__ == "__main__":
    main()