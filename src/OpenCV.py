import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

DISTANCE_TRANSFORM_THRESHOLD = 0.7
DILATION_ITERATIONS = 3
KERNEL_SIZE = 3



def to_uint8(img):
    img = img.astype(np.float32)
    lo, hi = img.min(), img.max()
    if hi > lo:
        img = (img - lo) / (hi - lo)   # normalize to [0, 1]
    else:
        img = np.zeros_like(img)
    return (img * 255).astype(np.uint8)


def canny(img: np.ndarray, lower=50, upper=150, blur=True):
    img8 = to_uint8(img)
    if img8.ndim == 3:
        img8 = cv2.cvtColor(img8, cv2.COLOR_RGB2GRAY)
    if blur:
        img8 = cv2.GaussianBlur(img8, (5, 5), 0)
    return cv2.Canny(img8, lower, upper)

def watershed(img):
    # for now passing in one image
    # should already be denoised
    img = np.squeeze(img)
    assert img.ndim == 2, f"expected 2D, got {img.ndim}"
    img8 = cv.normalize(img, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    # already single channel so no need to convert
    ret, thresh = cv.threshold(img8,0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)

    # noise removal (on boundaries)
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE),np.uint8)
    opening = cv.morphologyEx(thresh,cv.MORPH_OPEN,kernel, iterations = 2)
    
    # sure background area
    sure_bg = cv.dilate(opening,kernel,iterations=DILATION_ITERATIONS)
    
    # Finding sure foreground area
    dist_transform = cv.distanceTransform(opening,cv.DIST_L2,5)
    _, sure_fg = cv.threshold(dist_transform,DISTANCE_TRANSFORM_THRESHOLD*dist_transform.max(),255,0)
    
    # Finding unknown region
    sure_fg = np.uint8(sure_fg)
    unknown = cv.subtract(sure_bg,sure_fg)

    # Marker labelling
    _, markers = cv.connectedComponents(sure_fg)
    
    # Add one to all labels so that sure background is not 0, but 1
    markers = markers+1
    
    # Now, mark the region of unknown with zero
    markers[unknown==255] = 0

    # final step of segmentation is to apply watershed
    img_bgr = cv.cvtColor(img8, cv.COLOR_GRAY2BGR)

    markers = cv.watershed(img_bgr,markers) # requires 3 channels
    img_bgr[markers == -1] = [255,0,0]
    plt.imshow(img_bgr)
    plt.show()

def laplace(img):
    # normalize
    img = np.squeeze(img)
    assert img.ndim == 2, f"expected 2D, got {img.ndim}"
    img8 = cv.normalize(img, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

    # Apply Laplace function
    dst = cv.Laplacian(img8, cv.CV_16S, ksize=KERNEL_SIZE)
 
    # converting back to uint8
    abs_dst = cv.convertScaleAbs(dst)
 
    plt.imshow(abs_dst)
    plt.show()
