"""Train isolated MAHV context metadata self-attention variants.

The standard ``train.py`` entry point and ``DualTowerModel`` remain untouched.
This entry point reuses the established training loop but swaps only its model
factory for the experiment-only wrapper.
"""

from __future__ import annotations

import torch

import train as base_train
from casas.context_metadata_self_attention import (
    ContextMetadataSelfAttentionConfig,
    ContextMetadataSelfAttentionModel,
)


_create_base_model = base_train.create_model


def create_experimental_model(
    cfg: dict,
    device: torch.device,
) -> ContextMetadataSelfAttentionModel:
    experiment_cfg = cfg.get("context_metadata_self_attention")
    if not isinstance(experiment_cfg, dict):
        raise ValueError(
            "experimental entry point requires a "
            "'context_metadata_self_attention' config section"
        )
    if "variant" not in experiment_cfg:
        raise ValueError("context_metadata_self_attention.variant is required")

    base_model = _create_base_model(cfg, device)
    wrapped_model = ContextMetadataSelfAttentionModel(
        base_model=base_model,
        config=ContextMetadataSelfAttentionConfig(
            variant=str(experiment_cfg["variant"]),
            alpha_init=float(experiment_cfg.get("alpha_init", 0.01)),
        ),
    )
    return wrapped_model.to(device)


def main() -> None:
    base_train.create_model = create_experimental_model
    base_train.main()


if __name__ == "__main__":
    main()
