from pathlib import Path
import napari
import numpy as np

from sklearn.ensemble import RandomForestClassifier

from tifffile import imread, imwrite
from joblib import load

from neural_tube.classical import watershed
from utils.image_utils import get_imgs
from utils.cell_props_utils import cell_features, cell_labels, rf_make_predictions

def main():
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data" / "neural_tube_data" / "clean"
    data = get_imgs(data_dir, ".tif") # need to sort this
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

    clf = load(project_dir / "models" / "rf_neuraltube.joblib")
    assert isinstance(clf, RandomForestClassifier), "Must load a Random Forest"

    preds = rf_make_predictions(clf, ws)
    imwrite(data_dir.parent / "neural_tube_predictions.tif", preds)

    viewer = napari.Viewer()
    viewer.add_image(data, name="images")
    viewer.add_labels(ws, name="cells", visible=False)
    viewer.add_labels(preds, name="predictions", opacity=0.5)
    napari.run()


if __name__ == "__main__":
    main()