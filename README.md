# TorchModules

## Overview

TorchModules (`torch_modules`) is a small Python toolkit for PyTorch inference workflows. It bundles:

- A lightweight inference helper that picks a device, optionally enables float16, and prepares models and inputs
- A config-driven preprocessor built on `torchvision` transforms (v1 or v2)
- `torch.utils.data.Dataset` subclasses for feeding PIL images through a preprocessor (full images or crops from bounding boxes)

For the module layout and API details, see [src/torch_modules/README.md](src/torch_modules/README.md).

## Installation

From the package root (the directory containing `pyproject.toml`):

```bash
pip install .
```

For development:

```bash
pip install -e .
```

Dependencies are declared in `pyproject.toml` and installed automatically with the commands above. If you only need the libraries in a bare environment (without installing this package), you can still use:

```bash
pip install -r requirements.txt
```

To import without installing, add `src` to `PYTHONPATH` from this directory (`export PYTHONPATH=src`).

## Quick example

```python
import torch
from PIL import Image

from torch_modules.inference_manager import TorchInferenceManager
from torch_modules.preprocessor import TorchPreprocessor

manager = TorchInferenceManager(is_half_precision_enabled=True)
model = torch.nn.Identity()  # replace with your module
manager.setup_model(model)

config = {
    "transforms": [
        {"name": "ToTensor"},
        {
            "name": "Normalize",
            "params": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        },
    ],
}
preprocessor = TorchPreprocessor(config, is_v2_enabled=True)

pil = Image.new("RGB", (224, 224), color=(0, 128, 255))
batch = manager.preprocess_input(preprocessor(pil))
with torch.inference_mode():
    _ = model(batch)
```

## Notes

- `TorchInferenceManager` selects CUDA when available; on CPU it disables float16 for the model and inputs and warns (by design in this helper).
- `TorchPreprocessor` accepts either a plain `dict` or an OmegaConf `DictConfig` for the transform list.
