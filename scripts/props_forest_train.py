from pathlib import Path
import napari
import numpy as np

from scipy.spatial import cKDTree
from skimage.measure import regionprops
from skimage.exposure import rescale_intensity
from sklearn.ensemble import RandomForestClassifier
from tifffile import imread, imwrite
from re import split
from joblib import dump

from neural_tube.classical import watershed
from utils.image_utils import get_imgs, get_time
from utils.cell_props_utils import cell_features, cell_labels, rf_make_predictions

project_dir = Path(__file__).resolve().parent.parent

def main():
    data_dir = project_dir / "data" / "neural_tube_data" / "clean"
    images = get_imgs(data_dir, ".tif")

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
        X = np.concatenate(X_list) # no need for the first for loop
        y = []

        for frame, props in zip(paint.data, prop_list): # zip vs enumerate and indexing
            y_frame = cell_labels(props, frame)
            y.append(y_frame)

        y = np.concatenate(y)
        
        if not y.any(): # change the check to here
            print("paint at least one cell first")
            return

        clf.fit(X[y > 0], y[y > 0])
        preds = rf_make_predictions(clf, otsu)

        # lut = np.zeros((otsu.shape[0], otsu.max() + 1), dtype=np.uint8) # make a 2d lookup table
        # start = 0
        # for j, props in enumerate(prop_list):
        #     lut[j][[p.label for p in props]] = preds[start:start+len(props)]
        #     start += len(props) # missing this before

        # labels = np.stack([lut[j][o] for j, o in enumerate(otsu)]) # takes it out of the if statement twice and just one line
        if "prediction" in viewer.layers:
            viewer.layers["prediction"].data = preds
        else:
            viewer.add_labels(preds, name="prediction", opacity=0.5)

        # get data then iterate and save any that have anything drawn on it
        for j, p in enumerate(paint.data):
            if p.any():
                imwrite(project_dir / "data" / "cell_paints" / f"rf_label_{j}.tif", p)
            else:
                paint_path = paint_dir / f"rf_label_{j}.tif"
                paint_path.unlink(missing_ok=True)       

    napari.run()

    # save model object to disk
    dump(clf, project_dir / "models" / "rf_neuraltube.joblib", compress=3)


if __name__ == "__main__":
    main()