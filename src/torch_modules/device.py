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
    """

    CPU = "cpu"
    CUDA = "cuda"

    @classmethod
    def detect(cls) -> "Device":
        """
        Select the best available device.

        Returns
        -------
        Device
            ``Device.CUDA`` when a CUDA GPU is available, otherwise ``Device.CPU``.
        """
        return cls.CUDA if torch.cuda.is_available() else cls.CPU
