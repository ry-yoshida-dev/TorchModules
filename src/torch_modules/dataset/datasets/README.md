# datasets

## Overview

This folder contains concrete `TorchTensorDataset` implementations that turn PIL images into tensors using an injected preprocessor callable (typically a `TorchPreprocessor` instance).

## Classes

| Class | File | Description |
| ----- | ---- | ----------- |
| `ImageDataset` | [`image.py`](./image.py) | One `PIL.Image.Image` and an `(N, 4)` array of absolute **xyxy** boxes; each index crops the region and runs the preprocessor |
| `ImagesDataset` | [`images.py`](./images.py) | A list of PIL images; each index preprocesses the corresponding image |

## `ImageDataset`

- **Bounding boxes**: `xyxy_bboxes` must be two-dimensional with shape `(N, 4)` in **x1, y1, x2, y2** pixel coordinates. Invalid shapes raise `ValueError` in `__post_init__`.
- **Length**: `len(dataset)` equals `N`, the number of boxes (one sample per box).
- **Preprocessor**: type `Callable` in the source; in practice use a callable that accepts a PIL image and returns a `torch.Tensor` (for example `TorchPreprocessor`).

## `ImagesDataset`

- **Length**: matches `len(images)`.
- **Preprocessor**: same contract as for `ImageDataset`.

## Example

```python
import numpy as np
from PIL import Image

from torch_modules.dataset import ImageDataset, ImagesDataset
from torch_modules.preprocessor import TorchPreprocessor

config = {
    "transforms": [
        {"name": "ToTensor"},
    ],
}
prep = TorchPreprocessor(config)

pil = Image.new("RGB", (100, 100), color=(128, 64, 32))
boxes = np.array([[0, 0, 50, 50], [50, 50, 100, 100]], dtype=np.float64)
single_image_ds = ImageDataset(image=pil, xyxy_bboxes=boxes, preprocessor=prep)

many_ds = ImagesDataset(images=[pil, pil], preprocessor=prep)

idx0, tensor0 = single_image_ds[0]
assert idx0 == 0
assert tensor0.ndim >= 2
```
