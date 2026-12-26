"""Tests for `TorchPreprocessor`."""

import pytest
from omegaconf import DictConfig

from torch_modules import TorchPreprocessor


def test_config_that_does_not_resolve_to_a_dict_is_a_type_error() -> None:
    with pytest.raises(TypeError, match="config is not a dict"):
        TorchPreprocessor(DictConfig(None))


def test_config_without_transforms_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="ops is empty"):
        TorchPreprocessor(DictConfig({"transforms": []}))
