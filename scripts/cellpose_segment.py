from pathlib import Path
import numpy as np
import napari

import sys
sys.path.insert(0, "src")
from CellposeModel import CellposeModel

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "neural_tube_data"
data_path = data_dir / "denoised.npy"

def main():
    args = sys.argv[1:]

    save = display = False
    if "-s" in args:
        save = True
    if "-d" in args:
        display = True

    # load denoised data
    data = np.load(data_path)

    # track cells
    cpsam = CellposeModel()
    masks, flows, styles = cpsam.eval(data)
    masks = np.asarray(masks)

    if save:
        np.save(Path(data_dir, "cellpose_masks.npy"), masks)
        print("Saved")

    if display:
        viewer = napari.Viewer()
        viewer.add_image(data, name="images")
        viewer.add_labels(masks, name="cellpose labels")
        napari.run()




if __name__ == "__main__":
    main()