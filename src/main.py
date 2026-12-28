import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import napari
from scipy.ndimage import binary_fill_holes
import skimage
from skimage.measure import label, regionprops
from skimage.morphology import closing, opening, disk
from skimage.io import imread
from sklearn.cluster import KMeans

from ultrack.utils.array import array_apply
from napari.utils.notebook_display import nbscreenshot
from stardist.plot import render_label

from CellposeModel import CellposeModel
import classical
from cellpose import plot

from Ultrack import Ultrack
from Noise2Void import Noise2Void
from preprocessing import denoise, evaluate_psnr
from utils.image_utils import get_imgs


def cellpose(data_dir):
    model = CellposeModel(path=Path(data_dir, "neural_tube_data_raw_nucleusc1_membranec2"))

    imgs = get_imgs(model.folder, ".png")
    img = imgs[1]

    masks, flows, styles = model.eval_one(img=imgs[0])

    fig = plt.figure(figsize=(12, 5))
    plot.show_segmentation(fig, img, masks[0], flows[0][0])
    plt.tight_layout()
    plt.show()


def ultrack(data_dir):
    model = Ultrack(Path(data_dir, 'neural_tube_data_raw', 'nucleus'))
    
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
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data" / "neural_tube_data_raw" / "membrane"
    save_path = project_dir / "data" / "neural_tube_data" / "denoised.npy"

    props = skimage.measure.regionprops_table(frame, properties=("label", "area", "eccentricity", "solidity", "orientation", "perimeter"))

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



    # labels = np.array(labels)
    # tracker = Ultrack()
    # tracks_df, graph, tracked_labels = tracker.track(labels)

    # tracks_dir = project_dir / "outputs" / "tracks"

    # tracks_df = pd.read_csv(Path(tracks_dir, "tracks.csv"))
    # edges = pd.read_csv(Path(tracks_dir, "tracks_graph.csv"))

    # graph = {
    #     int(child): group["parent_id"].astype(int).tolist()
    #     for child, group in edges.groupby("track_id")
    # }

    # denoised = tifffile.imread(Path(tracks_dir, "denoised.tif"))
    # labels = tifffile.imread(Path(tracks_dir, "cellpose_(per-frame_IDs).tif"))
    # labels = np.array(labels)
    # for px in labels[0]:
    #     if not np.all(np.zeros(len(px)) == px):
    #         print(px)


    # tracked_labels = tifffile.imread(Path(tracks_dir, "tracked_(consistent_IDs).tif"))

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
    

    # cpsam = CellposeModel()
    # masks, flows, styles = cpsam.eval(denoised)
    # np.save("masks.npy", np.stack(masks))
    # masks = np.load("masks.npy")

    # track_cells(denoised, masks, Path(data_dir, 'neural_tube_data_raw', 'nucleus'))
    
if __name__ == "__main__":
    main()