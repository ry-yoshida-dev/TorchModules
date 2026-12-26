from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch.utils.data import Dataset


class TorchTensorDataset(ABC, Dataset[tuple[int, torch.Tensor]]):
    """
    Base class for all datasets.
    """
    @abstractmethod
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