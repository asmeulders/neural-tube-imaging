import matplotlib.pyplot as plt
from cellpose import plot
from pathlib import Path
import os
import re
from PIL import Image
import numpy as np
import cv2
import napari
from scipy.ndimage import binary_fill_holes
import skimage
from skimage.measure import label, regionprops
from skimage.morphology import closing, opening, disk
from skimage.io import imread
from sklearn.cluster import KMeans

import pandas as pd
import tifffile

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

    frame = classical.watershed(rescaled_data[0], h=0.05, max_size=20, otsu_threshold=1)

    props = skimage.measure.regionprops_table(frame, properties=("label", "area", "eccentricity", "solidity", "orientation", "perimeter"))

    # names = ["area", "eccentricity", "solidity", "orientation", "perimeter"]

    # fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(10, 9))
    # axs = axs.ravel()          # shape (3, 2) -> (6,)

    # for ax, name in zip(axs, names):
    #     ax.hist(props[name], bins=100, edgecolor="black")
    #     ax.set_title(name)
    #     ax.set_ylabel("Number of cells")

    # axs[-1].axis("off")        # hide the unused sixth plot
    # plt.tight_layout()
    # plt.show()


    region_ids = props["label"]
    X = np.column_stack([props["orientation"], props["area"]])

    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12) # standardize so area doesnt dominate (everything on a 0 to 1 scale)
    clusters = KMeans(n_clusters=7, random_state=0, n_init='auto').fit_predict(X)

    lut = np.zeros(frame.max() + 1, dtype=int)
    lut[region_ids] = clusters
    mask = lut[frame]
    mask = skimage.morphology.closing(mask, skimage.morphology.disk(3)) # close dark gaps between bright features


    # 3. Lookup table: region label -> cluster + 1 (0 stays background)
    lut = np.zeros(frame.max() + 1, dtype=int)
    lut[region_ids] = clusters + 1
    cluster_img = lut[frame]

    # fig, axs = plt.subplots(nrows=3, ncols=3, figsize=(10, 9))
    # axs = axs.ravel()
    # for i, ax in enumerate(axs):
    #     ax.imshow(cluster_img == i)
    
    # plt.tight_layout()
    # plt.show()

    center_ids = [2, 7]          # replace with your center clusters
    rough = np.isin(cluster_img, center_ids)

    # solidify into a band, then keep the largest blob
    band = closing(rough, disk(12))
    band = binary_fill_holes(band)
    band = opening(band, disk(10))  # cuts off stray outer cells
    blobs = label(band)
    band = blobs == np.bincount(blobs.ravel())[1:].argmax() + 1

    # classify each whole cell by where its centroid falls
    center_cells = [r.label for r in regionprops(frame)
                    if band[tuple(map(int, r.centroid))]]
    center = np.where(np.isin(frame, center_cells), frame, 0)
    outer = np.where(band | (frame == 0), 0, frame)
    outer[np.isin(frame, center_cells)] = 0

    plt.imshow(center)
    plt.show()
    plt.imshow(outer)
    plt.show()

    # 4. Color and overlay
    # overlay = skimage.color.label2rgb(cluster_img, image=rescaled_data[0], bg_label=0, alpha=0.4,
    #                     colors=["red", "green", "blue", "orange", "pink", "purple", "yellow", "white", "gray", "cyan"])

    # plt.imshow(overlay)
    # plt.axis("off")
    # plt.show()


    # labels = []
    # for frame in rescaled_data:
        # frame_label = classical.watershed(frame)
    #     labels.append(frame_label)

    # labels = np.array(labels)
    # tracker = Ultrack()
    # tracks_df, graph, tracked_labels = tracker.track(labels)

    # tracks_dir = os.path.join(project_dir, "outputs", "tracks")

    # tracks_df = pd.read_csv(os.path.join(tracks_dir, "tracks.csv"))
    # edges = pd.read_csv(os.path.join(tracks_dir, "tracks_graph.csv"))

    # graph = {
    #     int(child): group["parent_id"].astype(int).tolist()
    #     for child, group in edges.groupby("track_id")
    # }

    # denoised = tifffile.imread(os.path.join(tracks_dir, "denoised.tif"))
    # labels = tifffile.imread(os.path.join(tracks_dir, "cellpose_(per-frame_IDs).tif"))
    # labels = np.array(labels)
    # for px in labels[0]:
    #     if not np.all(np.zeros(len(px)) == px):
    #         print(px)


    # tracked_labels = tifffile.imread(os.path.join(tracks_dir, "tracked_(consistent_IDs).tif"))

    # viewer = napari.Viewer()
    # viewer.add_image(denoised, name="denoised")
    # viewer.add_labels(labels, name="cellpose (per-frame IDs)")
    # viewer.add_labels(tracked_labels, name="tracked (consistent IDs)")
    # viewer.add_tracks(
    #     tracks_df[["track_id", "t", "y", "x"]].to_numpy(),
    #     graph=graph,
    #     name="tracks",
    # )
    # napari.run()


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