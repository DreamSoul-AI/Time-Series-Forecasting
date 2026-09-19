"""
Dual-Tower V2 训练入口。

复用原始 train.py 的训练、评估、反标准化与 summary 逻辑，
只替换模型构造函数，保证 R8/R9/R10 与历史实验口径一致。
"""

from __future__ import annotations

import os
import sys

import torch

# 让 `import train` 与 `import casas...` 可解析
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train as base_train
from casas.dualtower2 import DualTowerConfig, DualTowerModel


def create_model(cfg: dict, device: torch.device) -> DualTowerModel:
    """使用 dualtower2 构造模型，其余训练流程沿用原始脚本。"""
    model_cfg = cfg.get("model", {})

    dual_cfg = DualTowerConfig(
        num_sensors=model_cfg.get("num_sensors", 16),
        d_model=model_cfg.get("d_model", 64),
        pred_len=model_cfg.get("pred_len", 96),
        dropout=model_cfg.get("dropout", 0.15),
        attention_heads=model_cfg.get("attention_heads", 4),
        context_layers=model_cfg.get("context_layers", 2),
        context_max_len=model_cfg.get("context_max_len", 256),
        down_sampling_window=model_cfg.get("down_sampling_window", 2),
        down_sampling_layers=model_cfg.get("down_sampling_layers", 3),
        moving_avg=model_cfg.get("moving_avg", 25),
        channel_independence=model_cfg.get("channel_independence", True),
        rff_dim=model_cfg.get("rff_dim", 16),
        rff_scale=model_cfg.get("rff_scale", 0.01),
        query_mlp_layers=model_cfg.get("query_mlp_layers", 2),
        query_mlp_hidden=model_cfg.get("query_mlp_hidden", 64),
        context_backbone=model_cfg.get("context_backbone", "legacy"),
        timemixer_pred_len=model_cfg.get("timemixer_pred_len", 0),
        enable_seq_mixing=model_cfg.get("enable_seq_mixing", False),
        seq_mixing_layers=model_cfg.get("seq_mixing_layers", 3),
        use_role_embedding=model_cfg.get("use_role_embedding", True),
        query_tower_mode=model_cfg.get("query_tower_mode", "auto"),
        query_backbone=model_cfg.get("query_backbone", "mlp"),
        query_input_mode=model_cfg.get("query_input_mode", "explicit_future"),
        interaction_mode=model_cfg.get("interaction_mode", "cross_attention"),
        prediction_mode=model_cfg.get("prediction_mode", "interaction_head"),
        context_head_input=model_cfg.get("context_head_input", "context_hidden"),
        head_mode=model_cfg.get("head_mode", "linear"),
        tm_decoder_input=model_cfg.get("tm_decoder_input", "context_hidden"),
        use_multiscale=model_cfg.get("use_multiscale", False),
        use_query_conditioning=model_cfg.get("use_query_conditioning", False),
        tm_condition_strength=model_cfg.get("tm_condition_strength", 0.1),
        tm_decoder_denorm=bool(model_cfg.get("tm_decoder_denorm", False)),
        context_pretrained_ckpt=model_cfg.get("context_pretrained_ckpt", ""),
        freeze_context=bool(model_cfg.get("freeze_context", False)),
        device=device.type,
    )
    return DualTowerModel(dual_cfg).to(device)


def main() -> None:
    # 直接复用原始训练脚本，只替换模型构造函数。
    base_train.create_model = create_model
    base_train.main()


if __name__ == "__main__":
    main()
