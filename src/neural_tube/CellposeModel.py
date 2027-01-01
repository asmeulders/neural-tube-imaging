import numpy as np
from pathlib import Path
from cellpose import models

class CellposeModel:
    def __init__(self, path=Path(""), gpu=True):
        self.model = models.CellposeModel(gpu=gpu)
        self.folder = path

    def set_folder(self, path: Path):
        self.folder = path

    def eval(self, imgs):
        # Converts to nparray to avoid inputting PNG directly
        imgs = [np.asarray(img) for img in imgs]
        masks, flows, styles = self.model.eval(
            imgs,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
        )
        return np.stack(masks), flows, styles

    def eval_one(self, img):
        imgs = [np.asarray(img)]
        return self.model.eval(imgs)
