from dataclasses import dataclass


@dataclass
class TorchParameters:
    """
    Parameters for the Torch module.
    
    Attributes:
    weights_path: str
        Path to the model weights.
    batch_size: int
        Batch size.
    is_half_precision_enabled: bool
        Whether to use half precision.
    """
    weights_path: str
    batch_size: int = 64
    is_half_precision_enabled: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be greater than 0. got {self.batch_size}")
        
