#!/usr/bin/env python3
"""Parity diagnostics between standalone TimeMixer and DualTower TimeMixer wrapper."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

CURRENT_DIR = Path(__file__).resolve().parent
TWO_TOWER_ROOT = CURRENT_DIR.parents[0]
REPO_ROOT = CURRENT_DIR.parents[1]
sys.path.insert(0, str(CURRENT_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from casas.dualtower2 import DualTowerConfig, DualTowerModel, TMStyleDecoderHead
from train_timemixer import _build_model_io, create_model, prepare_data, resolve_two_tower_path


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tensor_stats(diff: torch.Tensor) -> dict[str, float]:
    diff = diff.detach().float().reshape(-1)
    return {
        "max_abs": float(diff.abs().max().item()) if diff.numel() else 0.0,
        "mean_abs": float(diff.abs().mean().item()) if diff.numel() else 0.0,
        "rmse": float(torch.sqrt(torch.mean(diff.square())).item()) if diff.numel() else 0.0,
    }


def compare_tensors(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    return {
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        **tensor_stats(a - b),
    }


def prediction_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    diff = (pred - target).detach().float().reshape(-1)
    return {
        "mae": float(diff.abs().mean().item()),
        "rmse": float(torch.sqrt(torch.mean(diff.square())).item()),
        "bias": float(diff.mean().item()),
        "pred_std": float(pred.detach().float().std().item()),
        "target_std": float(target.detach().float().std().item()),
    }


def make_context_only_input(batch: dict, original_full_input: dict) -> dict:
    return {
        "data": batch["context_value"].float().to(original_full_input["data"].device),
        "sensor_ids": batch["context_sensor"].to(original_full_input["data"].device),
        "sensor_mask": batch.get("context_mask").to(original_full_input["data"].device),
        "time_emb": original_full_input["time_emb"],
        "time_mask": original_full_input["time_mask"],
    }


def extract_multiscale_encoder(tm_model, input_dict: dict) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    x_enc = input_dict["data"].float()
    batch_size = x_enc.size(0)
    if x_enc.size(1) < tm_model.seq_len:
        pad_len = tm_model.seq_len - x_enc.size(1)
        x_enc = torch.nn.functional.pad(x_enc, (0, 0, 0, pad_len), value=0)
    x_enc = x_enc[:, : tm_model.seq_len, :]

    multi_scale_inputs_fn = getattr(
        tm_model,
        f"_{tm_model.__class__.__name__}__multi_scale_process_inputs",
    )
    x_enc_sampling_list = multi_scale_inputs_fn(x_enc)
    token_device_emb_list = tm_model._multi_scale_process_sensor_embeddings(input_dict, x_enc.device)
    token_time_emb_list = tm_model._multi_scale_process_time_embeddings(input_dict, x_enc.device)
    sample_device_embed = None
    if token_device_emb_list is None:
        sample_device_embed = tm_model._build_sample_device_embedding(input_dict, batch_size, x_enc.device)

    x_list = []
    for i, x_scale in enumerate(x_enc_sampling_list):
        b_i, t_i, n_i = x_scale.size()
        x_scale = tm_model.normalize_layers[i](x_scale, "norm")
        if tm_model.channel_independence:
            x_scale = x_scale.permute(0, 2, 1).contiguous().reshape(b_i * n_i, t_i, 1)
        x_list.append(x_scale)

    x_list = tm_model.pre_enc(x_list)
    enc_out_list = []
    for i, x_scale in enumerate(x_list[0]):
        enc_out = tm_model.enc_embedding(x_scale, None)
        if token_device_emb_list is not None:
            scale_device_emb = token_device_emb_list[i]
            if tm_model.channel_independence:
                scale_device_emb = scale_device_emb.repeat_interleave(
                    x_enc_sampling_list[i].size(-1),
                    dim=0,
                )
            enc_out = enc_out + scale_device_emb
        else:
            if tm_model.channel_independence:
                bn = x_scale.size(0)
                n = tm_model.enc_in
                b_eff = max(1, bn // max(1, n))
                dev_emb_rep = sample_device_embed[:b_eff, :].repeat_interleave(n, dim=0).unsqueeze(1)
            else:
                dev_emb_rep = sample_device_embed.unsqueeze(1)
            enc_out = enc_out + dev_emb_rep

        if token_time_emb_list is not None:
            scale_time_emb = token_time_emb_list[i]
            if tm_model.channel_independence:
                scale_time_emb = scale_time_emb.repeat_interleave(
                    x_enc_sampling_list[i].size(-1),
                    dim=0,
                )
            enc_out = enc_out + scale_time_emb
        enc_out_list.append(enc_out)

    for pdm_block in tm_model.pdm_blocks:
        enc_out_list = pdm_block(enc_out_list)

    recovered = [
        tm_model._recover_fine_grained_hidden(enc_out, batch_size)
        for enc_out in enc_out_list
    ]
    return enc_out_list, x_list, recovered


def original_decoder(tm_model, enc_out_list: list[torch.Tensor], x_list, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    dec_out_list, _ = tm_model.future_multi_mixing(batch_size, enc_out_list, x_list)
    pre_denorm = torch.stack(dec_out_list, dim=-1).sum(-1)
    post_denorm = tm_model.normalize_layers[0](pre_denorm, "denorm")
    if post_denorm.shape[-1] != 1:
        post_denorm = post_denorm[:, :, tm_model.value_channel_idx : tm_model.value_channel_idx + 1]
    return pre_denorm, post_denorm


def copied_tmstyle_decoder(
    tm_model,
    seq_len: int,
    pred_len: int,
    d_model: int,
    recovered: list[torch.Tensor],
    use_denorm: bool = False,
) -> torch.Tensor:
    head = TMStyleDecoderHead(
        seq_len=seq_len,
        d_model=d_model,
        pred_len=pred_len,
        down_sampling_layers=tm_model.down_sampling_layers,
        down_sampling_window=tm_model.down_sampling_window,
        use_multiscale=True,
        denorm_layer=tm_model.normalize_layers[0] if use_denorm else None,
    ).to(recovered[0].device)
    for dst, src in zip(head.predict_layers, tm_model.predict_layers):
        dst.load_state_dict(src.state_dict())
    head.projection.load_state_dict(tm_model.projection_layer.state_dict())
    head.eval()
    with torch.no_grad():
        return head(
            context_hidden=recovered[0],
            context_mask=None,
            multi_scale_context_hidden=recovered,
            multi_scale_context_mask=None,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose TimeMixer/DualTower parity.")
    parser.add_argument("--config", default=str(TWO_TOWER_ROOT / "config_timemixer_ls019_32_noaux_mae.yml"))
    parser.add_argument("--checkpoint", default=None, help="Optional TimeMixer checkpoint.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--output-dir", default=str(TWO_TOWER_ROOT / "output" / "timemixer_parity_diagnostics"))
    args = parser.parse_args()

    torch.manual_seed(1234)
    cfg = load_config(Path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("train", {}).get("device", "cuda") == "cuda" else "cpu")
    dm, data_shape = prepare_data(cfg, device)
    original = create_model(cfg, data_shape, device)
    checkpoint_loaded = False
    if args.checkpoint:
        checkpoint = torch.load(resolve_two_tower_path(args.checkpoint), map_location=device)
        original.load_state_dict(checkpoint["model_state_dict"])
        checkpoint_loaded = True
    original.eval()

    tm_cfg = cfg.get("timemixer", {})
    dual_cfg = DualTowerConfig(
        num_sensors=len(dm.sensor_vocab or {}) or 18,
        d_model=tm_cfg.get("hidden_size", 64),
        pred_len=tm_cfg.get("pred_len", 4),
        dropout=tm_cfg.get("dropout", 0.15),
        attention_heads=4,
        context_layers=2,
        context_max_len=tm_cfg.get("seq_len", 32),
        down_sampling_window=tm_cfg.get("down_sampling_window", 2),
        down_sampling_layers=tm_cfg.get("down_sampling_layers", 3),
        moving_avg=tm_cfg.get("moving_avg", 25),
        channel_independence=tm_cfg.get("channel_independence", True),
        rff_dim=tm_cfg.get("rff_dim", 16),
        rff_scale=tm_cfg.get("rff_scale", 0.01),
        query_mlp_layers=2,
        query_mlp_hidden=tm_cfg.get("hidden_size", 64),
        context_backbone="timemixer_full",
        timemixer_pred_len=tm_cfg.get("pred_len", 4),
        prediction_mode="timemixer_direct",
        query_backbone="mlp",
        device=device.type,
    )
    dual = DualTowerModel(dual_cfg).to(device)
    dual.context_tower.timemixer_backbone.timemixer.load_state_dict(original.state_dict(), strict=False)
    dual.time_encoder.load_state_dict(original.shared_time_encoder.state_dict())
    dual.eval()

    loader = getattr(dm, f"{args.split}_dataloader")()
    batch = None
    for idx, candidate in enumerate(loader):
        if idx == args.batch_index:
            batch = candidate
            break
    if batch is None:
        raise IndexError(f"batch-index {args.batch_index} out of range")
    for key, value in list(batch.items()):
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device)

    with torch.no_grad():
        full_input = _build_model_io(original, batch, device)
        context_only_input = make_context_only_input(batch, full_input)
        original_full = original(full_input)
        original_context = original(context_only_input)
        dual_out = dual(batch)
        wrapper_outputs = dual.context_tower(
            batch["context_sensor"],
            batch["context_value"],
            batch["context_time"],
            anchor_time=batch["anchor_time"],
            key_padding_mask=batch["context_mask"],
        )

        original_enc, original_x_list, original_recovered = extract_multiscale_encoder(original, context_only_input)
        wrapper_enc, wrapper_x_list, wrapper_recovered = extract_multiscale_encoder(
            dual.context_tower.timemixer_backbone.timemixer,
            context_only_input,
        )
        original_pre_denorm, original_post_denorm = original_decoder(
            original,
            original_enc,
            original_x_list,
            batch["context_value"].size(0),
        )
        tmstyle_raw = copied_tmstyle_decoder(
            original,
            seq_len=tm_cfg.get("seq_len", 32),
            pred_len=tm_cfg.get("pred_len", 4),
            d_model=tm_cfg.get("hidden_size", 64),
            recovered=original_recovered,
            use_denorm=False,
        )
        tmstyle_denorm = copied_tmstyle_decoder(
            original,
            seq_len=tm_cfg.get("seq_len", 32),
            pred_len=tm_cfg.get("pred_len", 4),
            d_model=tm_cfg.get("hidden_size", 64),
            recovered=original_recovered,
            use_denorm=True,
        )

    target = full_input["data"][:, original.seq_len : original.seq_len + original.pred_len, :]
    report: dict[str, Any] = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "checkpoint_loaded": checkpoint_loaded,
        "split": args.split,
        "batch_index": args.batch_index,
        "batch_size": int(batch["context_value"].size(0)),
        "parity": {
            "original_context_vs_dualtower_direct_prediction": compare_tensors(
                original_context["predicted_steps"],
                dual_out["prediction"],
            ),
            "original_full_vs_dualtower_direct_prediction": compare_tensors(
                original_full["predicted_steps"],
                dual_out["prediction"],
            ),
            "original_full_vs_original_context_prediction": compare_tensors(
                original_full["predicted_steps"],
                original_context["predicted_steps"],
            ),
            "original_context_hidden_vs_dualtower_context_hidden": compare_tensors(
                original_context["context_hidden"],
                wrapper_outputs["context_hidden"],
            ),
            "original_context_hidden_vs_original_full_context_hidden": compare_tensors(
                original_context["context_hidden"],
                original_full["context_hidden"],
            ),
            "original_manual_decoder_vs_original_context_prediction": compare_tensors(
                original_post_denorm,
                original_context["predicted_steps"],
            ),
            "tmstyle_copied_raw_vs_original_pre_denorm": compare_tensors(
                tmstyle_raw,
                original_pre_denorm,
            ),
            "tmstyle_copied_raw_vs_original_post_denorm": compare_tensors(
                tmstyle_raw,
                original_post_denorm,
            ),
            "tmstyle_copied_denorm_vs_original_post_denorm": compare_tensors(
                tmstyle_denorm,
                original_post_denorm,
            ),
        },
        "multi_scale_hidden_parity": [
            compare_tensors(a, b)
            for a, b in zip(original_recovered, wrapper_recovered)
        ],
        "metrics_against_true_future": {
            "original_full": prediction_metrics(original_full["predicted_steps"], target),
            "original_context_only": prediction_metrics(original_context["predicted_steps"], target),
            "dualtower_direct_context_only": prediction_metrics(dual_out["prediction"], target),
            "original_decoder_pre_denorm": prediction_metrics(original_pre_denorm, target),
            "tmstyle_copied_raw": prediction_metrics(tmstyle_raw, target),
            "tmstyle_copied_denorm": prediction_metrics(tmstyle_denorm, target),
        },
        "target_stats": {
            "mean": float(target.mean().item()),
            "std": float(target.std().item()),
            "min": float(target.min().item()),
            "max": float(target.max().item()),
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.split}_batch{args.batch_index}_parity_report.json"
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "summary": report["parity"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
