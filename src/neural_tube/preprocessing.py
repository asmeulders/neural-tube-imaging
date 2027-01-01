import numpy as np
import cv2
from src.neural_tube.Noise2Void import Noise2Void
import skimage
import napari

def preprocess_img(img):
    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img8 = cv2.GaussianBlur(img, (5, 5), 0)

def denoise(imgs, display=False):
    void_model = Noise2Void()
    predictions, _ = void_model.predict(imgs)

    if display:
        diff = imgs[0].astype(np.float32) - predictions[0].squeeze().astype(np.float32)
        viewer = napari.Viewer()
        viewer.add_image(np.stack([im.squeeze() for im in imgs]), name="noisy input")
        viewer.add_image(np.stack([p.squeeze() for p in predictions]), name="denoised")
        viewer.add_image(diff, name="difference", colormap="turbo", contrast_limits=[-30, 30])
        napari.run()

    return predictions

def evaluate_psnr(imgs, predictions):
    avg_psnr = 0
    for img, pred in zip(imgs, predictions):
        avg_psnr += skimage.metrics.peak_signal_noise_ratio(img.astype(np.float32), pred, data_range=pred.max()-pred.min())
    avg_psnr /= len(imgs)
    return avg_psnr