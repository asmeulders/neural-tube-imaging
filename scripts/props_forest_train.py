from pathlib import Path
import napari
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import regionprops
from skimage.exposure import rescale_intensity
from sklearn.ensemble import RandomForestClassifier
import joblib

from tifffile import imread, imwrite
from re import split

import sys
sys.path.insert(0, "src")
from classical import watershed


project_dir = Path(__file__).resolve().parent.parent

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

def get_time(path: Path) -> int:
    num_str = split("_", path.stem)[-1]
    if not num_str.isdigit():
        raise TypeError(f"Wrong key type, expected digit: {num_str}")
    return int(num_str)

def main():
    data_dir = project_dir / "data" / "neural_tube_data" / "clean"
    image_paths = sorted(list(data_dir.glob("*.tif")), key=get_time)
    images = np.asarray(list(imread(im) for im in image_paths))

    lo, hi = np.percentile(images, (1, 99.5))
    images  = rescale_intensity(images, in_range=(lo, hi)) # may need to split up for long videos

    # otsu = []
    # for im in images:
    #     labels = watershed(im, h=0.05, max_size=20, otsu_threshold=1)
    #     otsu.append(labels)
    # otsu = np.asarray(otsu)
    # if load:
    otsu = imread(project_dir / "data" / "neural_tube_data" / "watershed_labels.tif")

    prop_list = []; X_list = []
    for label in otsu:
        props, X = cell_features(label)
        prop_list.append(props)
        X_list.append(X)

    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                random_state=0)
    
    paint_dir = project_dir / "data" / "cell_paints"
    paint_labels = np.zeros(otsu.shape, dtype=np.uint8)
    for p in paint_dir.iterdir():
        idx = get_time(p)
        labels = imread(p)
        paint_labels[idx] = labels

    viewer = napari.Viewer()
    viewer.add_image(images)
    viewer.add_labels(otsu, name="cells", opacity=0.2)
    paint = viewer.add_labels(paint_labels, name="paint")

    @viewer.bind_key("t")
    def train(viewer): # only does this for a single image
        # iterate over all in stack
        size = 0
        X = None
        for j, p in enumerate(paint.data):
            # maybe need to find what actually has data to determine shape
            # append whatever i use to the X and y arrays
            if p.any():
                size += len(prop_list[j])
                print(size)
                if X is None:
                    X = X_list[j]
                else:
                    print("concat")
                    X = np.concatenate((X, X_list[j]), axis=0)

        assert X is not None, "X cannot be None"

        # any with paint data add to training data
        y = np.zeros(size, dtype=int)
        start = 0
        for i, props in enumerate(prop_list):
            if paint.data[i].any():
                for j, p in enumerate(props):
                    v = paint.data[i][tuple(p.coords.T)]
                    if v.any():
                        y[start + j] = np.bincount(v[v > 0]).argmax()
                start += len(props)

        print(X.shape)
        clf.fit(X[y > 0], y[y > 0])

        lut = np.zeros((otsu.shape[0], otsu.max() + 1), dtype=np.uint8) # make a 2d lookup table
        preds = clf.predict(X)
        start = 0
        for j, props in enumerate(prop_list):
            lut[j][[p.label for p in props]] = preds[start:start+len(props)]
        # lut[[p.label for p in props]] = clf.predict(X) # will overwrite bc not unique labels in this case -> flatten and update labels? maybe just adjust for lookup table? 2d lookup table is answer
        if "prediction" in viewer.layers:
            viewer.layers["prediction"].data = lut[otsu]
        else:
            viewer.add_labels(lut[otsu], name="prediction", opacity=0.5)

    napari.run()

    # get data then iterate and save any that have anything drawn on it
    # for j, p in enumerate(paint.data):
    #     if p.any():
    #         imwrite(project_dir / "data" / "cell_paints" / f"rf_label_{j}.tif", p)


if __name__ == "__main__":
    main()