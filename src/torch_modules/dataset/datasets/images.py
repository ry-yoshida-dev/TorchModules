from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from PIL import Image

from ..dataset import TorchTensorDataset


@dataclass
class ImagesDataset(TorchTensorDataset):
    """
    Dataset class for creating batch from the PIL images by DataLoader of pytorch.

    Attributes:
    ----------
    images: list[Image.Image]
        The images.
    preprocessor: Callable
        The preprocessor to convert the Image.Image to the tensor.
    """
    images: list[Image.Image]
    preprocessor: Callable[[Image.Image], torch.Tensor]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(
        self, 
        idx: int
        ) -> tuple[int, torch.Tensor]:
        """
        Get the item at the given index.

        Parameters:
        --------
        idx: int
            The index of the item to get.

        Returns:
        --------
        tuple[int, torch.Tensor]: The index and the input tensor.
        """
        image = self.images[idx]
        input_ = self.preprocessor(image)
        return idx, input_