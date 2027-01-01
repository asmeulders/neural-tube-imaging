from pathlib import Path
import numpy as np
from PIL import Image

from re import split

def get_imgs(dir, extension, keep_list=False) -> np.ndarray | list[np.ndarray]:
    image_paths = sorted([
        p for p in Path(dir).iterdir() if p.is_file() and p.suffix.lower() == extension
    ], key=get_time)
    imgs = []
    for p in image_paths:
        arr = np.asarray(Image.open(p))
        assert arr.ndim == 2, f"unexpected image dimension. was {arr.ndim}"
        imgs.append(arr)
            
    return np.asarray(imgs) if not keep_list else imgs

def get_time(path: Path) -> int:
    num_str = split("_", path.stem)[-1]
    if not num_str.isdigit():
        raise TypeError(f"Wrong key type, expected digit: {num_str}")
    return int(num_str)