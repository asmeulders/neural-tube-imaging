import matplotlib.pyplot as plt
from cellpose import plot
from pathlib import Path
import os
import re
from PIL import Image
import numpy as np
import cv2
import napari
import skimage
from skimage.io import imread

from ultrack.utils.array import array_apply
from napari.utils.notebook_display import nbscreenshot
from stardist.plot import render_label

from CellposeModel import CellposeModel
import classical

from Ultrack import Ultrack
from Noise2Void import Noise2Void
from preprocessing import denoise, evaluate_psnr

def get_imgs(dir, extension) -> list[np.ndarray]:
    image_paths = sorted([
        p for p in Path(dir).iterdir() if p.suffix.lower() == extension
    ], key=natural_key)
    imgs = []
    for p in image_paths:
        arr = np.asarray(Image.open(p))
        assert arr.ndim == 2, f"unexpected image dimension. was {arr.ndim}"
        imgs.append(arr)
            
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
    
    edge = classical.canny(img=img)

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

def track_cells(images, masks, dir):
    """images: list of (H, W) denoised frames; masks: list of (H, W) label arrays, in time order."""
    stack = np.stack([np.squeeze(im) for im in images])
    labels = np.stack(masks).astype(np.int32)   # shape (T, Y, X)

    tracker = Ultrack(dir)
    tracks_df, graph, tracked_labels = tracker.track(labels)

    viewer = napari.Viewer()
    lo, hi = np.percentile(stack, (1, 99.8))
    viewer.add_image(stack, name="denoised", contrast_limits=(lo, hi))
    viewer.add_labels(labels, name="cellpose (per-frame IDs)")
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
    save_path = os.path.join(project_dir, "data", "neural_tube_data", "denoised.npy")

    # imgs = get_imgs(data_dir, ".png")

    # n2v_model = Noise2Void()
    # n2v_model.train(imgs)

    # denoised = denoise(imgs)
    # data = np.array(denoised)

    data = np.load(save_path)

    lo, hi = np.percentile(data, (1, 99.5))

    rescaled_data  = skimage.exposure.rescale_intensity(data, in_range=(lo, hi)) # may need to split up for long videos

    labels = []
    for frame in rescaled_data:
        frame_label = classical.watershed(frame)
        labels.append(frame_label)

    labels = np.array(labels)
    tracker = Ultrack()
    tracks_df, graph, tracked_labels = tracker.track(labels)


    viewer = napari.Viewer()
    viewer.add_image(rescaled_data, name="denoised")
    viewer.add_labels(labels, name="cellpose (per-frame IDs)")
    viewer.add_labels(tracked_labels, name="tracked (consistent IDs)")
    viewer.add_tracks(
        tracks_df[["track_id", "t", "y", "x"]].to_numpy(),
        graph=graph,
        name="tracks",
    )
    napari.run()


    # edged = classical.canny(img)

    # contours, hierarchy = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # cv2.drawContours(img, contours, -1, (255,0,0), 1)
    # plt.imshow(img)
    # plt.show()
    

    # cpsam = CellposeModel()
    # masks, flows, styles = cpsam.eval(denoised)
    # np.save("masks.npy", np.stack(masks))
    # masks = np.load("masks.npy")

    # track_cells(denoised, masks, os.path.join(data_dir, 'neural_tube_data_raw', 'nucleus'))
    
if __name__ == "__main__":
    main()