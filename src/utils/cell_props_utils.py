import numpy as np

from skimage.measure import regionprops
from scipy.spatial import KDTree


def cell_features(cells):
    """
    Returns:
        props: regionprops(cells)
        X: area, cos orientation, sin orientation, eccentricity, 
            same above but for nearest neighbors
            and distance from center line
    """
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
    _, idx = KDTree(rc).query(rc, k=min(9, len(props)))
    return props, np.column_stack([own, own[idx].mean(axis=1), dist])


def cell_labels(props, paint):
    """Labels a cell based on the majority predicted label"""
    y = np.zeros(len(props), dtype=int)
    for j, p in enumerate(props):
        v = paint[tuple(p.coords.T)]
        if v.any():
            y[j] = np.bincount(v[v > 0]).argmax()
    return y


def rf_make_predictions(clf, watershed_data):
    """takes in watershed data and makes a prediction on inner or outer"""
    preds = []
    for ws_slice in watershed_data:
        props, X = cell_features(ws_slice)
        lut = np.zeros(ws_slice.max() + 1, dtype=np.uint8)
        lut[[p.label for p in props]] = clf.predict(X)
        preds.append(lut[ws_slice])

    return np.stack(preds)
