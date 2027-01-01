"""PyTorch adapter (optional extra ``robustera[torch]``).

Images arrive as NumPy ``(N, H, W[, C])`` arrays (uint8 or float in [0, 1]); the adapter
converts them to ``(N, C, H, W)`` float tensors, applies optional per-channel
normalisation, runs the module in ``eval()`` mode under ``torch.inference_mode()`` and
returns softmax probabilities (classification) or outputs (regression).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from robustera.adapters.base import BaseAdapter, Capabilities, Task
from robustera.core.errors import AdapterError


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as e:  # pragma: no cover - exercised only without torch
        raise AdapterError("TorchAdapter requires `pip install robustera[torch]`") from e
    return torch


class TorchAdapter(BaseAdapter):
    """Run a PyTorch module on CPU by default.

    Set ``device="auto"`` to prefer CUDA, then Apple MPS, then CPU.
    Explicit CUDA or MPS requests raise ``AdapterError`` if unavailable.
    """

    def __init__(
        self,
        module: Any,
        *,
        task: Task = "classification",
        classes: Sequence[Any] | None = None,
        device: str = "cpu",
        batch_size: int = 256,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        channels_last_input: bool = True,
    ) -> None:
        torch = _require_torch()
        if not isinstance(module, torch.nn.Module):
            raise AdapterError("module must be a torch.nn.Module")
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise AdapterError("device='cuda' requested but CUDA is not available")
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise AdapterError("device='mps' requested but MPS is not available")
        self.torch = torch
        self.module = module.to(dev).eval()
        self.device = dev
        self.batch_size = int(batch_size)
        self.mean = (
            None
            if mean is None
            else torch.tensor(mean, dtype=torch.float32, device=dev).view(1, -1, 1, 1)
        )
        self.std = (
            None
            if std is None
            else torch.tensor(std, dtype=torch.float32, device=dev).view(1, -1, 1, 1)
        )
        self.channels_last_input = channels_last_input
        if task == "classification":
            if classes is None:
                raise AdapterError("classification requires classes (output column order)")
            self.classes_ = np.asarray(classes)
        else:
            self.classes_ = None
        self.capabilities = Capabilities(
            task=task, predict_proba=task == "classification", device=str(dev), modality="image"
        )

    def _to_tensor(self, X: Any) -> Any:
        torch = self.torch
        arr = np.asarray(X)
        x = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float32)
        if x.ndim == 3:
            x = x[:, None, :, :]
        elif self.channels_last_input:
            x = np.transpose(x, (0, 3, 1, 2))
        t = torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
        if self.mean is not None:
            t = t - self.mean
        if self.std is not None:
            t = t / self.std
        return t

    def _forward(self, X: Any) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            out = self.module(self._to_tensor(X))
            if self.capabilities.task == "classification":
                out = torch.softmax(out, dim=1)
            return out.detach().cpu().numpy().astype(float)

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.capabilities.task != "classification":
            raise AdapterError("predict_proba is only defined for classification")
        return self._forward(X)

    def predict(self, X: Any) -> np.ndarray:
        out = self._forward(X)
        if self.capabilities.task == "classification":
            assert self.classes_ is not None
            return np.asarray(self.classes_)[np.argmax(out, axis=1)]
        return out.reshape(len(out), -1)[:, 0]

    def fingerprint(self) -> str:
        h = hashlib.sha256(type(self.module).__qualname__.encode())
        for k, v in sorted(self.module.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
