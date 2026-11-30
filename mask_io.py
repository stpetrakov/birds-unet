"""PNG label decoding shared by the dataset and dependency-light audit tools."""

import numpy as np
from PIL import Image


def mask_first_channel(image):
    """Keep 0/255 label indices; decode other palettes and use the first channel."""
    if image.mode == "P":
        indices = np.asarray(image)
        if not ((indices != 0) & (indices != 255)).any():
            return Image.fromarray(indices)
        image = image.convert("RGB")
    if image.mode == "1":
        return image.convert("L")
    return image.getchannel(0)
