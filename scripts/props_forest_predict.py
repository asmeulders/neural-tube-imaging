from pathlib import Path
import napari
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import regionprops
from sklearn.ensemble import RandomForestClassifier
import joblib

from tifffile import imread, imwrite
from re import split

import sys

sys.path.insert(0, "src")
from classical import watershed


def get_time(path: Path) -> int:
    num_str = split("_", path.stem)[-1]
    if not num_str.isdigit():
        raise TypeError(f"Wrong key type, expected digit: {num_str}")
    return int(num_str)


def cell_features(cells):
    """One feature row per cell: own shape, neighbor average, midline distance."""
    props = regionprops(cells)
    rc = np.array([p.centroid for p in props])
    theta = np.array([p.orientation for p in props])

    m, b = np.polyfit(rc[:, 1], rc[:, 0], 1)
    dist = np.abs(rc[:, 0] - (m * rc[:, 1] + b)) / np.sqrt(1 + m**2)

    own = np.column_stack([
        np.log([p.area for p in props]),
        np.cos(2 * theta),
        np.sin(2 * theta),
        [p.eccentricity for p in props],
    ])
    _, idx = cKDTree(rc).query(rc, k=min(9, len(props)))
    return props, np.column_stack([own, own[idx].mean(axis=1), dist])


def cell_labels(props, paint):
    """Majority paint value in each cell (0 = unpainted)."""
    y = np.zeros(len(props), dtype=int)
    for j, p in enumerate(props):
        v = paint[tuple(p.coords.T)]
        if v.any():
            y[j] = np.bincount(v[v > 0]).argmax()
    return y


def main():
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data" / "neural_tube_data" / "clean"
    data = imread(sorted(data_dir.iterdir(), key=get_time)) # need to sort this
    ws = imread(project_dir / "data" / "neural_tube_data" / "watershed_labels.tif") # if load

    paint_paths = list((project_dir / "data" / "cell_paints").glob("rf_label_*.tif"))
    if not paint_paths:
        raise SystemExit("No rf_label_<slice>.tif files found")

    X_train, y_train = [], []
    for ws_slice, path in zip(ws, paint_paths):
        i = int(path.stem.split("_")[-1])
        # props, X = cell_features(watershed(data[i])) if not load
        props, X = cell_features(ws_slice)
        y = cell_labels(props, imread(path))
        X_train.append(X[y > 0])
        y_train.append(y[y > 0])
        print(f"slice {i}: {(y == 1).sum()} center, {(y == 2).sum()} outer")

    clf = joblib.load(project_dir / "models" / "rf_neuraltube.joblib")
    assert isinstance(clf, RandomForestClassifier), "Must load a Random Forest"
    
    cells_all, preds = [], []
    for i, ws_slice in enumerate(ws):
        props, X = cell_features(ws_slice)
        lut = np.zeros(ws_slice.max() + 1, dtype=np.uint8)
        lut[[p.label for p in props]] = clf.predict(X)
        cells_all.append(ws_slice)
        preds.append(lut[ws_slice])
        print(f"predicted slice {i + 1}/{len(data)}")

    preds = np.stack(preds)
    imwrite(data_dir.parent / "neural_tube_predictions.tif", preds)

    viewer = napari.Viewer()
    viewer.add_image(data, name="images")
    viewer.add_labels(np.stack(cells_all), name="cells", visible=False)
    viewer.add_labels(preds, name="predictions", opacity=0.5)
    napari.run()


if __name__ == "__main__":
    main()