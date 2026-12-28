from pathlib import Path
import napari
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import regionprops
from skimage.exposure import rescale_intensity
from sklearn.ensemble import RandomForestClassifier

import sys
sys.path.insert(0, "src")
from classical import watershed

def main():
    # image = one 2D slice, out = its watershed labels
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data" / "neural_tube_data_raw" / "membrane"
    save_path = project_dir / "data" / "neural_tube_data" / "denoised.npy"

    data = np.load(save_path)
    image = data[29]

    lo, hi = np.percentile(image, (1, 99.5))
    image  = rescale_intensity(image, in_range=(lo, hi)) # may need to split up for long videos

    out = watershed(image, h=0.05, max_size=20, otsu_threshold=1)

    def cell_features(cells):
        props = regionprops(cells)
        rc = np.array([p.centroid for p in props])
        theta = np.array([p.orientation for p in props])

        # distance from a line fit through the cell centroids
        m, b = np.polyfit(rc[:, 1], rc[:, 0], 1)
        dist = np.abs(rc[:, 0] - (m * rc[:, 1] + b)) / np.sqrt(1 + m**2)

        own = np.column_stack([
            np.log([p.area for p in props]),
            np.cos(2 * theta),
            np.sin(2 * theta),
            [p.eccentricity for p in props],
        ])
        # average over each cell and its 8 nearest neighbors
        _, idx = cKDTree(rc).query(rc, k=min(9, len(props)))
        return props, np.column_stack([own, own[idx].mean(axis=1), dist])

    props, X = cell_features(out)
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                random_state=0)

    viewer = napari.Viewer()
    viewer.add_image(image)
    viewer.add_labels(out, name="cells", opacity=0.2)
    paint = viewer.add_labels(np.zeros(out.shape, dtype=np.uint8), name="paint")

    @viewer.bind_key("t")
    def train(viewer):
        y = np.zeros(len(props), dtype=int)
        for j, p in enumerate(props):
            v = paint.data[tuple(p.coords.T)]
            if v.any():
                y[j] = np.bincount(v[v > 0]).argmax()
        clf.fit(X[y > 0], y[y > 0])

        lut = np.zeros(out.max() + 1, dtype=np.uint8)
        lut[[p.label for p in props]] = clf.predict(X)
        if "prediction" in viewer.layers:
            viewer.layers["prediction"].data = lut[out]
        else:
            viewer.add_labels(lut[out], name="prediction", opacity=0.5)

    napari.run()
    np.save("cell_paint.npy", paint.data)

if __name__ == "__main__":
    main()