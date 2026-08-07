# torch_modules

## Overview

The `torch_modules` package groups utilities for running PyTorch models on tensors or PIL images: device and dtype handling, torchvision-based preprocessing, and small `Dataset` helpers for batched loading.

## Components

| Component | Description |
| --------- | ----------- |
| [`device.py`](./device.py) | `Device`: `StrEnum` of `cpu`/`cuda`, with `Device.detect()` picking the available one |
| [`inference_manager.py`](./inference_manager.py) | `TorchInferenceManager`: device selection, optional half precision, `setup_model`, `preprocess_input` |
| [`preprocessor.py`](./preprocessor.py) | `TorchPreprocessor`: build `Compose` from a config dict / `DictConfig` (v1 or v2 transforms) |
| [`dataset/`](./dataset/README.md) | Abstract `TorchTensorDataset` and concrete image datasets |

## `TorchInferenceManager`

- **Device**: uses CUDA when `torch.cuda.is_available()`, otherwise CPU.
- **Half precision**: when `is_half_precision_enabled=True`, calls `model.half()` in `setup_model` and casts inputs in `preprocess_input`. Float16 is turned off on CPU (with a warning) because it is not supported for this path.

## `TorchPreprocessor`

- **Config shape**: a mapping with a `"transforms"` key, whose value is a list of objects like `{"name": "<TransformClassName>", "params": {...}}`. Empty pipelines are rejected.
- **Lambda preset**: for `{"name": "Lambda", "params": {"func_name": "bgr_conversion"}}`, the implementation swaps RGB channel order to BGR via `x[[2, 1, 0], ...]`.
- **Dtype strings**: if a transform param contains `"dtype"` as a string (for example `"float32"`), it is resolved with `getattr(torch, ...)`.
- **OmegaConf**: `DictConfig` instances are converted with `OmegaConf.to_container(..., resolve=True)` before building transforms.

## Dataset helpers

See [dataset/README.md](./dataset/README.md) for `TorchTensorDataset`, `ImageDataset`, and `ImagesDataset`.

## Importing

With `PYTHONPATH` pointing at the parent of `torch_modules` (the `src` directory):

```python
from torch_modules.inference_manager import TorchInferenceManager
from torch_modules.preprocessor import TorchPreprocessor
from torch_modules.dataset import ImageDataset, ImagesDataset, TorchTensorDataset
```
