from pathlib import Path

import napari
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import regionprops
from sklearn.ensemble import RandomForestClassifier

import sys

sys.path.insert(0, "src")
from classical import watershed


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
    project = Path(__file__).resolve().parent.parent
    data_path = project / "data" / "neural_tube_data" / "denoised.npy"
    data = np.load(data_path)

    paint_paths = sorted((project / "cell_paints").glob("cell_paint_*.npy"))
    if not paint_paths:
        raise SystemExit("No cell_paint_<slice>.npy files found")

    X_train, y_train = [], []
    for path in paint_paths:
        i = int(path.stem.split("_")[-1]) - 1
        props, X = cell_features(watershed(data[i]))
        y = cell_labels(props, np.load(path))
        X_train.append(X[y > 0])
        y_train.append(y[y > 0])
        print(f"slice {i}: {(y == 1).sum()} center, {(y == 2).sum()} outer")

    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                 random_state=0, n_jobs=-1)
    clf.fit(np.concatenate(X_train), np.concatenate(y_train))

    cells_all, preds = [], []
    for i, image in enumerate(data):
        cells = watershed(image)
        props, X = cell_features(cells)
        lut = np.zeros(cells.max() + 1, dtype=np.uint8)
        lut[[p.label for p in props]] = clf.predict(X)
        cells_all.append(cells)
        preds.append(lut[cells])
        print(f"predicted slice {i + 1}/{len(data)}")
    preds = np.stack(preds)

    np.save(data_path.parent / "cell_predictions.npy", preds)

    viewer = napari.Viewer()
    viewer.add_image(data, name="images")
    viewer.add_labels(np.stack(cells_all), name="cells", visible=False)
    viewer.add_labels(preds, name="predictions", opacity=0.5)
    napari.run()


if __name__ == "__main__":
    main()