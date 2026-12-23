import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, filters, measure, morphology, segmentation
from skimage.feature import peak_local_max
import cv2 as cv
from matplotlib import pyplot as plt

DISTANCE_TRANSFORM_THRESHOLD = 0.7
DILATION_ITERATIONS = 3
KERNEL_SIZE = 3


def canny(img: np.ndarray, lower=50, upper=150):
    img8 = cv.normalize(img, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    return cv.Canny(img8, lower, upper)

def watershed(img, h=0.05, max_size=20, otsu_threshold=0.5):
    # for now passing in one image
    # should already be denoised
    img = np.squeeze(img).astype(np.float32) # range from 0 to 1, removes excess dimensions
    assert img.ndim == 2, f"expected 2D, got {img.ndim}" # checks the dimensoins
    lo, hi = np.percentile(img, (1, 99.5)) # lose detail in extremes but prevents an outlier from messing up our scaling
    img = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1) # makes sure we dont go outside of value bounds
                                                        # also makes even across different images since values may have different meanings in the context of other intensity environments
                                                        # dont divide by zero
    
    # gives us the mask of the cell mass
    mask = img > otsu_threshold * filters.threshold_otsu(img) # get threshold value, creates a mask of the foreground and the background
    mask = morphology.closing(mask, morphology.disk(3)) # close dark gaps between bright features
    mask = ndi.binary_fill_holes(mask) # fills holes on inside

    # gives us the labeling
    markers = measure.label(morphology.h_minima(img, h)) # finds the valleys we want and labels them
                                                            # getting number of labels doesnt help here because we do more processing later on that removes some small objects
    labels = segmentation.watershed(img, markers, mask=mask) # performs watershed
    return morphology.remove_small_objects(labels, max_size=max_size) # removes small objects (prevents some over division)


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
