from __future__ import annotations

import warnings

import torch


def select_device(gpu_fraction: float = 0.7) -> torch.device:
    """
    Select CUDA when available and apply per-process memory limit.

    Args:
        gpu_fraction: Fraction of visible GPU memory for this process.

    Returns:
        torch.device("cuda") when available, otherwise torch.device("cpu").
    """
    if torch.cuda.is_available():
        fraction = min(max(gpu_fraction, 0.1), 1.0)
        try:
            torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Failed to set GPU memory fraction: {exc}", RuntimeWarning)

        torch.backends.cudnn.benchmark = False
        props = torch.cuda.get_device_properties(0)
        total_gb = props.total_memory / (1024**3)
        usable_gb = total_gb * fraction
        print(
            f"[gpu_utils] device={props.name}, total={total_gb:.2f} GB, "
            f"limit={fraction:.2f}, usable={usable_gb:.2f} GB"
        )
        return torch.device("cuda")

    print("[gpu_utils] CUDA not available, using CPU.")
    return torch.device("cpu")
