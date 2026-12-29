from pathlib import Path
import napari
import numpy as np

from skimage.io import imsave

import sys
sys.path.insert(0, "src")
from utils.image_utils import get_imgs
from Noise2Void import Noise2Void

def main():
    args = sys.argv[1:]

    save = display = False
    if "-s" in args:
        save = True
    if "-d" in args:
        display = True

    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data" / "neural_tube_data_raw" / "membrane"
    
    imgs = get_imgs(data_dir, ".png")

    model = Noise2Void(Path(project_dir, "outputs"))
    model.train(imgs)
    print("N2V trained")

    predictions, _ = model.predict(imgs)
    print("Images denoised")

    if save:
        clean_dir = project_dir / "data" / "neural_tube_data" / "clean"
        if not clean_dir.is_dir():
            clean_dir.mkdir(parents=True)
        for j, im in enumerate(predictions):
            imsave(clean_dir / f"membrane_{j}.tif", im)
        # save_path = project_dir / "data" / "neural_tube_data" / "denoised.npy"
        # np.save(save_path, predictions)
        print("Images saved")

    if display:
        viewer = napari.Viewer()
        viewer.add_image(np.stack(imgs), name="original image")
        viewer.add_image(np.stack(predictions), name="denoised images")
        viewer.canvas.grid.enabled = True
        viewer.canvas.grid.shape = (1, 2)
        viewer.canvas.grid.spacing = 0.05
        napari.run()


if __name__ == "__main__":
    main()