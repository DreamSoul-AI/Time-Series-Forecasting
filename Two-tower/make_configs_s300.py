"""Single-block (5-minute) arms: copy R1 / R5 configs, change only query_span_sec 1800 -> 300 (plus dir and note)."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
ARMS = {"S300_R5_last_deterministic": "R5_last_deterministic", "S300_R1_last_velocity": "R1_last_velocity"}
for name, src in ARMS.items():
    cfg = yaml.safe_load((ROOT / "configs" / f"{src}.yml").read_text())
    assert cfg["query_config"]["query_span_sec"] == 1800
    cfg["query_config"]["query_span_sec"] = 300
    cfg["checkpoint"]["dir"] = f"/root/autodl-tmp/hh103_query_denoiser_20261101/output/{name}"
    cfg["experiment_note"] = f"Single 5-minute block model: {src} with query_span_sec 300; nothing else changed."
    (ROOT / "configs" / f"{name}.yml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print("wrote", name)
