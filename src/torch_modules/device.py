from enum import StrEnum

import torch


class Device(StrEnum):
    """
    Torch compute device.

    Attributes
    ----------
    CPU : str
        Run on the CPU.
    CUDA : str
        Run on a CUDA GPU.
    MPS : str
        Run on an Apple Silicon GPU through Metal Performance Shaders.
    """

    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"

    @classmethod
    def detect(cls) -> "Device":
        """
        Select the best available device.

        Returns
        -------
        Device
            ``Device.CUDA`` when a CUDA GPU is available, ``Device.MPS`` when an
            Apple Silicon GPU is available, otherwise ``Device.CPU``.
        """
        if torch.cuda.is_available():
            return cls.CUDA
        if torch.backends.mps.is_available():
            return cls.MPS
        return cls.CPU

    @property
    def torch_device(self) -> torch.device:
        """
        Return this device as a ``torch.device``.

        Returns
        -------
        torch.device
            Torch device corresponding to this enum member.
        """
        return torch.device(self.value)
