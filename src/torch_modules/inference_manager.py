
import warnings

import torch

from .device import Device


class TorchInferenceManager:
    """
    Manager for inference with PyTorch.
    
    Attributes
    ----------
    device: torch.device
        The device to use for inference.
    is_half_precision_enabled: bool
        Whether to use half precision for the input tensor.
    """
    def __init__(
        self, 
        is_half_precision_enabled: bool = True
        ):
        """
        Initialize the TorchInferenceManager.

        Parameters
        ----------
        is_half_precision_enabled: bool
            Whether to cast the model and inputs to float16 on the selected device.
        """
        self.device = Device.detect().torch_device
        self.is_half_precision_enabled = is_half_precision_enabled
        if self.is_half_precision_enabled and self.device.type == "cpu":
            warnings.warn(
                "TorchInferenceManager disables float16 on CPU and uses float32 instead."
            )
            self.is_half_precision_enabled = False

    def setup_model(
        self, 
        model: torch.nn.Module
        ) -> None:
        """
        Setup the model for inference.

        Parameters
        ----------
        model: torch.nn.Module
            The model to setup for inference.
        """
        if self.is_half_precision_enabled:
            model.half()
        model.eval()
        model.to(self.device)

    def preprocess_input(
        self, 
        input_: torch.Tensor
        ) -> torch.Tensor:
        """
        Preprocess the input tensor for inference.

        Parameters
        ----------
        input_: torch.Tensor
            The input tensor to preprocess.
        """
        input_ = input_.to(self.device)
        if self.is_half_precision_enabled:
            input_ = input_.half()

        return input_

    @property
    def is_gpu_available(self) -> bool:
        """
        Check if the GPU is available.

        Returns
        -------
        bool
            True if the GPU is available, False otherwise.
        """
        return self.device.type in (Device.CUDA, Device.MPS)
