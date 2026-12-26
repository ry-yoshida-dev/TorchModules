
from collections.abc import Callable
from typing import Any, cast

import torch
import torchvision.transforms as T  # pyright: ignore[reportMissingTypeStubs]
import torchvision.transforms.v2 as T_v2  # pyright: ignore[reportMissingTypeStubs]
from omegaconf import DictConfig, OmegaConf
from PIL import Image


class TorchPreprocessor:
    """
    Preprocessor class for applying a sequence of torchvision transforms.

    Supports both torchvision.transforms (v1) and torchvision.transforms.v2 (v2),
    selectable via the is_v2_enabled flag.

    Attributes:
        config (dict): Configuration dictionary specifying transforms and their parameters.
        is_v2_enabled (bool): Flag to switch between v1 and v2 transforms.
        transform (callable): Composed transform callable constructed from the config.
    """

    def __init__(
        self, 
        config: dict[str, Any] | DictConfig, 
        is_v2_enabled: bool = True
        ):
        """
        Initialize the torch_preprocessor with given configuration.

        Parameters
        ----------
        config: dict | DictConfig
            Dictionary specifying the list of transforms and their parameters.
            examples:
            config = {
                "transforms": [
                    {"name": "ToTensor"},
                    {"name": "Normalize", "params": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}},
                ]
            }
        is_v2_enabled: bool, optional
            If True, use torchvision.transforms.v2. Defaults to True.

        Raises
        ------
        TypeError
            If a DictConfig does not resolve to a dict, such as one that holds None.
        """
        if isinstance(config, DictConfig):
            new_config = OmegaConf.to_container(config, resolve=True)
            if not isinstance(new_config, dict):
                raise TypeError(f"config is not a dict. got {type(new_config)}")
            config = cast(dict[str, Any], new_config)
        
        self.is_v2_enabled = is_v2_enabled
            
        self.processor: T.Compose | T_v2.Compose = self._build_transforms(config)

    def _build_transforms(
        self, 
        config: dict[str, Any]
        ) -> T.Compose | T_v2.Compose:
        """
        Build the composed transform pipeline based on the configuration.

        Parameters
        ----------
        config: dict
            Configuration dictionary with "transforms" key listing transform specs.

        Returns
        -------
        callable: Composed transform callable.
        
        Raises
        ------
        ValueError: If a specified transform name is not found in the selected transforms library.
        """

        LAMBDA_PRESETS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
            "bgr_conversion": lambda x: x[[2, 1, 0], ...]
            }
        ops: list[Any] = []
        transform_lib = T_v2 if self.is_v2_enabled else T

        for item in config.get("transforms", []):
            name = item["name"]
            if name == "Lambda":
                func_name = item["params"]["func_name"]
                func = LAMBDA_PRESETS[func_name]
                ops.append(transform_lib.Lambda(func))
                continue
            
            params = item.get("params", {})

            if "dtype" in params and isinstance(params["dtype"], str):
                params["dtype"] = getattr(torch, params["dtype"])

            if not hasattr(transform_lib, name):
                raise ValueError(
                    f"Transform '{name}' not found in "
                    f"{'torchvision.transforms.v2' if self.is_v2_enabled else 'torchvision.transforms'}"
                )

            transform_cls = getattr(transform_lib, name)
            ops.append(transform_cls(**params) if params else transform_cls())

        if not ops:
            raise ValueError("ops is empty. at least one transform is required (ToTensor etc.). ")

        return transform_lib.Compose(ops)

    def __call__(
        self, 
        image: Image.Image | torch.Tensor
        ) -> torch.Tensor:
        """
        Apply the composed transform pipeline to the given image.

        Parameters
        ----------
        image: Image.Image | torch.Tensor
            Input image to transform.

        Returns:
            Transformed image.
        """
        output: torch.Tensor = cast(torch.Tensor, self.processor(image))
        return output
