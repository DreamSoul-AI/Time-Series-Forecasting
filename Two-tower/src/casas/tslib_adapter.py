"""Adapters for running upstream Time-Series-Library models on CASAS batches."""

from __future__ import annotations

import importlib
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch
import torch.nn as nn


SUPPORTED_TSLIB_MODELS = {
    "dlinear": "DLinear",
    "tsmixer": "TSMixer",
    "patchtst": "PatchTST",
    "timesnet": "TimesNet",
    "timemixer": "TimeMixer",
}


@dataclass(frozen=True)
class TSLibAdapterConfig:
    model_name: str
    tslib_root: str = ""
    seq_len: int = 32
    pred_len: int = 4
    enc_in: int = 1
    d_model: int = 64
    d_ff: int = 128
    e_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.1
    moving_avg: int = 25
    top_k: int = 3
    num_kernels: int = 6
    factor: int = 3
    activation: str = "gelu"
    embed: str = "fixed"
    freq: str = "h"
    channel_independence: bool = True
    down_sampling_layers: int = 3
    down_sampling_window: int = 2
    down_sampling_method: str = "avg"
    decomp_method: str = "moving_avg"
    use_norm: int = 1
    patch_len: int = 8
    patch_stride: int = 4
    dlinear_individual: bool = False
    context_padding_mode: str = "reject"


def default_tslib_root() -> Path:
    return Path(__file__).resolve().parents[2] / "external" / "Time-Series-Library"


def _canonical_model_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in SUPPORTED_TSLIB_MODELS:
        supported = ", ".join(SUPPORTED_TSLIB_MODELS.values())
        raise ValueError(f"Unsupported TSLib model {name!r}. Supported: {supported}")
    return SUPPORTED_TSLIB_MODELS[key]


def _module_is_under(module: Any, root: Path) -> bool:
    module_file = getattr(module, "__file__", None)
    if not module_file:
        return False
    try:
        Path(module_file).resolve().relative_to(root)
    except ValueError:
        return False
    return True


def _load_upstream_model_module(model_name: str, tslib_root: Path):
    """Import one upstream model without copying or modifying TSLib sources."""
    root = tslib_root.resolve()
    model_file = root / "models" / f"{model_name}.py"
    if not model_file.is_file():
        raise FileNotFoundError(f"TSLib model file not found: {model_file}")

    for package_name in ("layers", "models"):
        loaded = sys.modules.get(package_name)
        if loaded is not None and not _module_is_under(loaded, root):
            origin = getattr(loaded, "__file__", "<unknown>")
            raise RuntimeError(
                f"Cannot load TSLib because top-level package {package_name!r} "
                f"is already loaded from {origin}"
            )

    root_text = str(root)
    inserted = root_text not in sys.path
    if inserted:
        sys.path.insert(0, root_text)
    try:
        importlib.invalidate_caches()
        module = importlib.import_module(f"models.{model_name}")
    finally:
        if inserted:
            try:
                sys.path.remove(root_text)
            except ValueError:
                pass

    if not _module_is_under(module, root):
        origin = getattr(module, "__file__", "<unknown>")
        raise RuntimeError(f"Loaded models.{model_name} from unexpected path: {origin}")
    return module


def _upstream_namespace(cfg: TSLibAdapterConfig) -> SimpleNamespace:
    """Provide the common TSLib forecasting fields used by the selected models."""
    return SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=int(cfg.seq_len),
        label_len=0,
        pred_len=int(cfg.pred_len),
        enc_in=int(cfg.enc_in),
        dec_in=int(cfg.enc_in),
        c_out=int(cfg.enc_in),
        d_model=int(cfg.d_model),
        d_ff=int(cfg.d_ff),
        e_layers=int(cfg.e_layers),
        d_layers=1,
        n_heads=int(cfg.n_heads),
        dropout=float(cfg.dropout),
        moving_avg=int(cfg.moving_avg),
        top_k=int(cfg.top_k),
        num_kernels=int(cfg.num_kernels),
        factor=int(cfg.factor),
        activation=str(cfg.activation),
        embed=str(cfg.embed),
        freq=str(cfg.freq),
        channel_independence=bool(cfg.channel_independence),
        down_sampling_layers=int(cfg.down_sampling_layers),
        down_sampling_window=int(cfg.down_sampling_window),
        down_sampling_method=str(cfg.down_sampling_method),
        decomp_method=str(cfg.decomp_method),
        use_norm=int(cfg.use_norm),
        output_attention=False,
    )


class TSLibForecastAdapter(nn.Module):
    """Expose a strict ``[B, 32, 1] -> [B, 4, 1]`` CASAS model interface.

    Only ``context_value`` is read from a batch. Decoder values are always zeros,
    which makes target leakage structurally impossible in this adapter.
    """

    def __init__(self, cfg: TSLibAdapterConfig):
        super().__init__()
        if cfg.seq_len <= 0 or cfg.pred_len <= 0 or cfg.enc_in <= 0:
            raise ValueError("seq_len, pred_len, and enc_in must be positive")

        model_name = _canonical_model_name(cfg.model_name)
        tslib_root = Path(cfg.tslib_root).expanduser() if cfg.tslib_root else default_tslib_root()
        module = _load_upstream_model_module(model_name, tslib_root)
        upstream_cfg = _upstream_namespace(cfg)

        if model_name == "PatchTST":
            model = module.Model(
                upstream_cfg,
                patch_len=int(cfg.patch_len),
                stride=int(cfg.patch_stride),
            )
        elif model_name == "DLinear":
            model = module.Model(upstream_cfg, individual=bool(cfg.dlinear_individual))
        else:
            model = module.Model(upstream_cfg)

        self.cfg = cfg
        self.model_name = model_name
        self.tslib_root = str(tslib_root.resolve())
        self.upstream_model = model
        self.context_padding_mode = str(cfg.context_padding_mode).strip().lower()
        if self.context_padding_mode not in {"reject", "left_zero"}:
            raise ValueError(
                "context_padding_mode must be 'reject' or 'left_zero', "
                f"got {cfg.context_padding_mode!r}"
            )

    def settings(self) -> dict[str, Any]:
        settings = asdict(self.cfg)
        settings["model_name"] = self.model_name
        settings["tslib_root"] = self.tslib_root
        return settings

    def _validate_context(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if "context_value" not in batch:
            raise KeyError("TSLibForecastAdapter requires batch['context_value']")
        context = batch["context_value"].float()
        expected = (int(self.cfg.seq_len), int(self.cfg.enc_in))
        if context.ndim != 3 or tuple(context.shape[1:]) != expected:
            raise ValueError(
                f"Expected context_value [B, {expected[0]}, {expected[1]}], "
                f"got {tuple(context.shape)}"
            )

        context_mask = batch.get("context_mask")
        if context_mask is not None:
            if context_mask.shape != context.shape[:2]:
                raise ValueError(
                    f"context_mask shape {tuple(context_mask.shape)} does not match "
                    f"context {tuple(context.shape[:2])}"
                )
            context_mask = context_mask.to(device=context.device, dtype=torch.bool)
            if self.context_padding_mode == "reject" and bool(context_mask.any().item()):
                raise ValueError(
                    "TSLib S2S baselines require exactly seq_len valid target events; "
                    "padded or masked context was provided"
                )
            if self.context_padding_mode == "left_zero":
                valid = ~context_mask
                lengths = valid.sum(dim=1)
                ranks = valid.cumsum(dim=1) - 1
                destination = context.shape[1] - lengths.unsqueeze(1) + ranks
                aligned = torch.zeros_like(context)
                batch_index = torch.arange(context.shape[0], device=context.device).unsqueeze(1)
                batch_index = batch_index.expand_as(valid)
                aligned[batch_index[valid], destination[valid]] = context[valid]
                context = aligned
        return context

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x_enc = self._validate_context(batch)
        batch_size = x_enc.shape[0]
        x_dec = x_enc.new_zeros((batch_size, int(self.cfg.pred_len), int(self.cfg.enc_in)))
        prediction = self.upstream_model(x_enc, None, x_dec, None)

        if not isinstance(prediction, torch.Tensor):
            raise TypeError(
                f"TSLib {self.model_name} returned {type(prediction).__name__}, expected Tensor"
            )
        expected_shape = (batch_size, int(self.cfg.pred_len), int(self.cfg.enc_in))
        if tuple(prediction.shape) != expected_shape:
            raise RuntimeError(
                f"TSLib {self.model_name} returned {tuple(prediction.shape)}, "
                f"expected {expected_shape}"
            )
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(f"TSLib {self.model_name} produced non-finite predictions")
        return {"prediction": prediction}
