from pathlib import Path
import numpy as np
from PIL import Image
import re

def get_imgs(dir, extension) -> list[np.ndarray]:
    image_paths = sorted([
        p for p in Path(dir).iterdir() if p.is_file() and p.suffix.lower() == extension
    ], key=natural_key)
    imgs = []
    for p in image_paths:
        arr = np.asarray(Image.open(p))
        assert arr.ndim == 2, f"unexpected image dimension. was {arr.ndim}"
        imgs.append(arr)
            
    return imgs

def natural_key(p) -> list[int|str]:
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]