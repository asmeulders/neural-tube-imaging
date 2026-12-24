import os
import napari
import numpy as np
from functools import partial
from skimage import future, feature
from sklearn.ensemble import RandomForestClassifier

curr_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(curr_dir)
data_path = os.path.join(project_dir, "data", "neural_tube_data", "denoised.npy")
data = np.load(data_path)
image = data[29]
image = np.array(image)
print(image.shape)

features_func = partial(feature.multiscale_basic_features,
                        intensity=True, edges=True, texture=True,
                        sigma_min=1, sigma_max=16,
                        channel_axis=None)

features = features_func(image)
clf = RandomForestClassifier(n_estimators=100, max_depth=10,
                             max_samples=0.05, n_jobs=-1)

viewer = napari.Viewer()
viewer.add_image(image, name="image")
scribbles = viewer.add_labels(np.zeros(image.shape[:2], dtype=np.uint8),
                              name="scribbles")

@viewer.bind_key("t")
def train(viewer):
    future.fit_segmenter(scribbles.data, features, clf)
    pred = future.predict_segmenter(features, clf)
    if "prediction" in viewer.layers:
        viewer.layers["prediction"].data = pred
    else:
        viewer.add_labels(pred, name="prediction", opacity=0.4)

napari.run()