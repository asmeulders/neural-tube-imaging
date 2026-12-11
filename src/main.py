import matplotlib.pyplot as plt
from cellpose import plot
from pathlib import Path
import os
import re
from PIL import Image
import numpy as np
import napari
import skimage
from skimage.io import imread

from ultrack.utils.array import array_apply
from napari.utils.notebook_display import nbscreenshot
from stardist.plot import render_label

from CellposeModel import CellposeModel
import OpenCV
import cv2
from Ultrack import Ultrack
from Noise2Void import Noise2Void

def get_imgs(dir, extension) -> list[np.ndarray]:
    image_paths = sorted([
        p for p in Path(dir).iterdir() if p.suffix.lower() == extension
    ])
    imgs = []
    for p in image_paths:
        arr = np.asarray(Image.open(p))
        if arr.ndim == 2:
            # already single-channel
            imgs.append(arr)
        elif arr.ndim == 3:
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            imgs.append(arr)
        else:
            raise ValueError(f"Unexpected image shape {arr.shape} for {p}")
    return imgs

def natural_key(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]

def cellpose(data_dir):
    model = CellposeModel(path=os.path.join(data_dir, "neural_tube_data_raw_nucleusc1_membranec2"))

    imgs = get_imgs(model.folder, ".png")
    img = imgs[1]

    masks, flows, styles = model.eval_one(img=imgs[0])

    fig = plt.figure(figsize=(12, 5))
    plot.show_segmentation(fig, img, masks[0], flows[0][0])
    plt.tight_layout()
    plt.show()


def canny(data_dir):
    dir = os.path.join(data_dir, "neural_tube_data_raw_nucleusc1_membranec2")

    imgs = get_imgs(dir, ".png")
    img = np.asarray(imgs[1])
    
    edge = OpenCV.canny(img=img)

    plt.imshow(edge, cmap="gray")
    plt.show()

def ultrack(data_dir):
    model = Ultrack(os.path.join(data_dir, 'neural_tube_data_raw', 'nucleus'))
    
    files = sorted(Path(model.folder).glob("*.png"))
    files = sorted(files, key=natural_key)

    stack = np.stack([imread(f) for f in files])

    labels = np.zeros(stack.shape, dtype=np.int32)
    for t in range(stack.shape[0]):
        labels[t], _ = model.predict(stack[t])

    tracks_df, graph, tracked_labels = model.track(labels)

    viewer = napari.Viewer()
    lo, hi = np.percentile(stack, (1, 99.8)) # from normalization, default values from normalize in predict
    viewer.add_image(stack, name="raw", contrast_limits=(lo, hi))
    viewer.add_labels(labels, name="stardist (per-frame IDs)")
    viewer.add_labels(tracked_labels, name="tracked (consistent IDs)")
    viewer.add_tracks(
        tracks_df[["track_id", "t", "y", "x"]].to_numpy(),
        graph=graph,
        name="tracks",
    )
    napari.run()

def main():
    src_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(src_dir)
    data_dir = os.path.join(project_dir, "data", "neural_tube_data_raw", "membrane")

    imgs = get_imgs(data_dir, ".png")
    void_model = Noise2Void()
    print(void_model.careamist.get_checkpoints())
    # void_model.train(imgs)

    # predictions, _ = void_model.predict(imgs)

    # avg_psnr = 0
    # for img, pred in zip(imgs, predictions):
    #     avg_psnr += skimage.metrics.peak_signal_noise_ratio(img.astype(np.float32), pred, data_range=pred.max()-pred.min())
    # avg_psnr /= len(imgs)
    # print("Average PSNR:", avg_psnr)

    # viewer = napari.Viewer()
    # viewer.add_image(np.stack([im.squeeze() for im in imgs]), name="noisy input")
    # viewer.add_image(np.stack([p.squeeze() for p in predictions]), name="denoised")
    # napari.run()


if __name__ == "__main__":
    main()