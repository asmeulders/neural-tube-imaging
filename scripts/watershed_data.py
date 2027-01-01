from pathlib import Path
import numpy as np
import skimage
import napari

import sys
sys.path.insert(0, "src")
from classical import watershed

def main():
    args = sys.argv[1:]
    
    save = display = False
    if "-s" in args:
        save = True
    if "-d" in args:
        display = True

    project_dir = Path(__file__).resolve().parent.parent

    # load denoised data
    save_path = project_dir / "data" / "neural_tube_data" / "denoised.npy"
    data = np.load(save_path)

    # rescale data so outliers don't impact watershed
    # may need to split up for longer videos
    lo, hi = np.percentile(data, (1, 99.5))
    rescaled_data  = skimage.exposure.rescale_intensity(data, in_range=(lo, hi))

    # run watershed on all frames in time-lapse
    labels = []
    for frame in rescaled_data:
        frame_label = watershed(frame)
        labels.append(frame_label)

    labels = np.stack(labels)

    if save:
        skimage.io.imsave(Path(project_dir, "data", "neural_tube_data", "watershed_labels.tif"), labels)

    if display:
        viewer = napari.Viewer()
        viewer.add_image(data, name="images")
        viewer.add_labels(labels, name="cell labels")
        napari.run()


if __name__ == "__main__":
    main()