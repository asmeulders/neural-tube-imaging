from pathlib import Path
import numpy as np
import napari
import tifffile
import json
import sys

from skimage.exposure import rescale_intensity
from ultrack.utils import labels_to_contours

from neural_tube.CellposeModel import CellposeModel
from neural_tube.Ultrack import Ultrack
from neural_tube.classical import watershed
from utils.image_utils import get_imgs

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "neural_tube_data" / "clean"

def segment(data, ws, cp):
    segmentations = []
    if ws:
        lo, hi = np.percentile(data, (1, 99.5))
        rescaled_data  = rescale_intensity(data, in_range=(lo, hi))
        segmentations.append(np.stack([watershed(f) for f in rescaled_data]))
        print("watershed done")

    if cp:
        model = CellposeModel()
        segmentations.append(model.eval(data)[0])

    return segmentations

def track():
    pass

def main():
    args = sys.argv[1:]

    ws = True; cp = False
    if "-seg_method" not in args:
        print("Need to include segmentation method")
        sys.exit(1)
    if "-seg_method" in args:
        index = args.index("-seg_method")
        if args[index+1] == "cellpose":
            ws = False
            cp = True
            print("Using Cellpose")
        elif args[index+1] == "both":
            cp = True
            print("Using both")
        else:
            print("Using watershed")

    save = display = False
    if "-s" in args:
        save = True
    if "-d" in args:
        display = True

    data = get_imgs(data_dir, ".tif")

    labels = segment(data, ws, cp)

    model = Ultrack(Path("outputs"))
    # just pass a list of labels in to get multiple
    tracks_df, graph, tracked_labels = model.track(labels)
    print("Tracked")

    if save:
        tracks_df.to_csv(Path(data_dir, "tracks.csv"), index=False)
        with open(data_dir / "graph.json", "w", encoding="utf-8") as f:
            graph_clean = {int(k): np.asarray(v).tolist() for k, v in graph.items()}
            json.dump(graph_clean, f, indent=4)

        tifffile.imwrite(data_dir / "tracked_labels.ome.tiff", tracked_labels, metadata={'axes': 'TYX'})
        print("saved")

    if display:
        viewer = napari.Viewer()
        viewer.add_image(data, name="images")
        viewer.add_labels(tracked_labels, name="labels")
        viewer.add_tracks(
            tracks_df[["track_id", "t", "y", "x"]].to_numpy(),
            graph=graph,
            name="tracks"
        )
        napari.run()


if __name__ == "__main__":
    main()