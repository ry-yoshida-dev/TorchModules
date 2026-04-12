# dataset

## Overview

The `torch_modules.dataset` subpackage defines a thin abstract base for PyTorch `Dataset` objects that always return an index together with a preprocessed tensor, plus concrete implementations for PIL-based image loading.

## Components

| Component | Description |
| --------- | ----------- |
| [`dataset.py`](./dataset.py) | `TorchTensorDataset`: abstract `Dataset[tuple[int, torch.Tensor]]` with `__getitem__(idx) -> (idx, tensor)` |
| [`datasets/`](./datasets/README.md) | `ImageDataset` (crops from one image + xyxy boxes) and `ImagesDataset` (list of images) |

## `TorchTensorDataset`

Subclasses must implement `__getitem__` to return `(index, torch.Tensor)` so callers (for example a `DataLoader` collate function) can align model outputs with source indices or crops.

Concrete classes live under [`datasets/`](./datasets/README.md).

## Public exports

The package `__init__` re-exports:

- `TorchTensorDataset`
- `ImageDataset`
- `ImagesDataset`

```python
from torch_modules.dataset import TorchTensorDataset, ImageDataset, ImagesDataset
```
