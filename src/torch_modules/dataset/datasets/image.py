from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from ..dataset import TorchTensorDataset


@dataclass
class ImageDataset(TorchTensorDataset):
    """
    Dataset of crops from one PIL image, for use with PyTorch's DataLoader.

    Attributes:
    ----------
    image: Image.Image
        The image.
    xyxy_bboxes: np.ndarray
        The bounding boxes with absolute coordinates (x1, y1, x2, y2) format in the image.
    preprocessor: Callable
        The preprocessor to convert the Image.Image to the tensor.
    """
    image: Image.Image
    xyxy_bboxes: np.ndarray
    preprocessor: Callable[[Image.Image], torch.Tensor]

    def __post_init__(self) -> None:
        if self.xyxy_bboxes.ndim != 2:
            raise ValueError(f"xyxy_bboxes must be a 2D array, got {self.xyxy_bboxes}")
        if self.xyxy_bboxes.shape[1] != 4:
            raise ValueError(f"xyxy_bboxes must be a 2D array with shape (N, 4), got {self.xyxy_bboxes.shape}")

    def __len__(self) -> int:
        return len(self.xyxy_bboxes)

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
        bbox = self.xyxy_bboxes[idx]
        image = self.image.crop(bbox)
        input_ = self.preprocessor(image)
        return idx, input_