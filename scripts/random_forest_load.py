import os
from pathlib import Path
import napari
import numpy as np
from functools import partial
from scipy.ndimage import binary_fill_holes
from skimage import future, feature
from sklearn.ensemble import RandomForestClassifier
from skimage.morphology import remove_small_objects, disk, opening, closing

curr_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(curr_dir)
data_path = os.path.join(project_dir, "data", "neural_tube_data", "denoised.npy")
scribble_paths = sorted(Path(os.path.join(project_dir, "scribbles")).glob("*.npy"))
data = np.load(data_path)
masks = [np.load(s) for s in scribble_paths]

features_func = partial(feature.multiscale_basic_features,
                        intensity=True, edges=True, texture=True,
                        sigma_min=1, sigma_max=16,
                        channel_axis=None)

clf = RandomForestClassifier(n_estimators=100, max_depth=10,
                             max_samples=0.05, n_jobs=-1)

feats = [features_func(im) for im in data]
X, y = [], []
for path, m in zip(scribble_paths, masks):
    i = int(path.stem.split("_")[-1]) - 1
    f = features_func(data[i])
    X.append(f[m > 0])
    y.append(m[m > 0])
clf.fit(np.concatenate(X), np.concatenate(y))

out_dir = os.path.dirname(data_path)

def predict(frame):
    footprint = disk(10)
    mask = future.predict_segmenter(features_func(frame), clf) == 1
    mask = remove_small_objects(mask, max_size=64)
    mask = closing(mask, footprint)
    mask = binary_fill_holes(mask)
    mask = opening(mask, footprint)
    return mask

preds = np.stack([predict(frame) for frame in data]).astype(np.uint8)

# iterations = 10
# mask = preds
# for i in range(1, iterations):
#     footprint = disk(2*i + 1)[np.newaxis]
#     mask = closing(mask, footprint)
#     mask = opening(mask, footprint)

result = data.copy()
result[preds == 1] = 0

np.save(os.path.join(out_dir, "predictions.npy"), preds)
np.save(os.path.join(out_dir, "masked.npy"), result)

viewer = napari.Viewer()
viewer.add_image(data, name="images")
viewer.add_labels(preds, name="predictions", opacity=0.4)

napari.run()