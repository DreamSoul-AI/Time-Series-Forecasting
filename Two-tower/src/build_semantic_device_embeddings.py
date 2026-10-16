"""Build frozen text embeddings for semantic smart-home device descriptions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def _resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _area_records(metadata: dict) -> list[dict]:
    areas = metadata.get("house", {}).get("areas", [])
    if not areas:
        raise ValueError("house.areas must contain at least one area")
    names = [str(area["name"]) for area in areas]
    if len(names) != len(set(names)):
        raise ValueError("house.areas contains duplicate area names")
    return areas


def validate_metadata(metadata: dict) -> None:
    house = metadata.get("house", {})
    if not house.get("id") or not house.get("layout_summary"):
        raise ValueError("house.id and house.layout_summary are required")
    areas = _area_records(metadata)
    devices = metadata.get("devices", {})
    if not devices:
        raise ValueError("devices must contain at least one device")
    if not metadata.get("device_function"):
        raise ValueError("device_function is required")

    area_names = {str(area["name"]) for area in areas}
    roster = {}
    for area in areas:
        for device_name in area.get("devices", []):
            device_name = str(device_name)
            if device_name in roster:
                raise ValueError(f"{device_name} appears in multiple area rosters")
            roster[device_name] = str(area["name"])

    for device_name, device in devices.items():
        area_name = str(device.get("area", ""))
        if area_name not in area_names:
            raise ValueError(f"{device_name} references unknown area {area_name!r}")
        if roster.get(str(device_name)) != area_name:
            raise ValueError(
                f"{device_name} area mismatch: devices={area_name!r}, "
                f"area roster={roster.get(str(device_name))!r}"
            )
        if not device.get("placement"):
            raise ValueError(f"{device_name}.placement is required")

    missing = sorted(set(roster) - {str(name) for name in devices})
    extra = sorted({str(name) for name in devices} - set(roster))
    if missing or extra:
        raise ValueError(f"area/device roster mismatch: missing={missing}, extra={extra}")


def render_device_sections(metadata: dict) -> dict[str, dict[str, str]]:
    """Render separately encoded fields for the semantic-device demo."""
    validate_metadata(metadata)
    house = metadata["house"]
    areas = _area_records(metadata)
    function = " ".join(str(metadata["device_function"]).split())
    layout = " ".join(str(house["layout_summary"]).split())
    area_geometry = " ".join(
        f"{area['name']}: {' '.join(str(area['geometry']).split())}"
        for area in areas
    )
    area_devices = " ".join(
        f"{area['name']}: {', '.join(str(name) for name in area.get('devices', []))}."
        for area in areas
    )

    sections = {}
    for device_name in sorted(metadata["devices"]):
        device = metadata["devices"][device_name]
        sections[str(device_name)] = {
            "device_identity": " ".join(
                [
                    f"Device name: {device_name}.",
                    f"Device function: {function}",
                ]
            ),
            "house_layout": " ".join(
                [
                    f"House layout: {layout}",
                    f"Areas and geometric relationships: {area_geometry}",
                ]
            ),
            "area_device_roster": f"Device names by area: {area_devices}",
            "current_location": " ".join(
                [
                    f"Current device area: {device['area']}.",
                    f"Current device placement: {' '.join(str(device['placement']).split())}",
                ]
            ),
        }
    return sections


def render_device_texts(metadata: dict) -> dict[str, str]:
    """Render the complete human-readable text in the agreed field order."""
    sections = render_device_sections(metadata)
    return {
        device_name: " ".join(device_sections.values())
        for device_name, device_sections in sections.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata",
        default="metadata/device_semantics/hh101.yml",
        help="House/device semantic metadata YAML",
    )
    parser.add_argument(
        "--output",
        default="metadata/device_semantics/hh101_all_minilm_l6_v2.npz",
        help="Output NPZ containing sensor_names and embeddings",
    )
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument(
        "--cache-dir",
        default="/root/autodl-tmp/huggingface",
        help="Hugging Face cache directory (kept off the system disk by default)",
    )
    parser.add_argument(
        "--rendered-text-output",
        default="metadata/device_semantics/hh101_rendered_texts.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = _resolve_project_path(args.metadata)
    output_path = _resolve_project_path(args.output)
    rendered_path = _resolve_project_path(args.rendered_text_output)
    cache_dir = str(Path(args.cache_dir).expanduser().resolve())
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", cache_dir)

    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    sections = render_device_sections(metadata)
    texts = {
        device_name: " ".join(device_sections.values())
        for device_name, device_sections in sections.items()
    }
    sensor_names = sorted(texts)

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(args.encoder, device="cpu", cache_folder=cache_dir)
    section_names = [
        "device_identity",
        "house_layout",
        "area_device_roster",
        "current_location",
    ]
    section_sentences = [
        sections[device_name][section_name]
        for device_name in sensor_names
        for section_name in section_names
    ]
    tokenized = encoder.tokenizer(
        section_sentences,
        add_special_tokens=True,
        truncation=False,
    )["input_ids"]
    token_counts = [len(tokens) for tokens in tokenized]
    over_limit = [
        (sensor_names[idx // len(section_names)], section_names[idx % len(section_names)], count)
        for idx, count in enumerate(token_counts)
        if count > encoder.max_seq_length
    ]
    if over_limit:
        raise ValueError(
            f"Semantic text sections exceed encoder max_seq_length="
            f"{encoder.max_seq_length}: {over_limit}"
        )
    section_embeddings = encoder.encode(
        section_sentences,
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    base_dim = int(section_embeddings.shape[1])
    embeddings = section_embeddings.reshape(
        len(sensor_names),
        len(section_names) * base_dim,
    )
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(sensor_names):
        raise RuntimeError(f"Unexpected embedding shape: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise RuntimeError("Encoder produced non-finite embeddings")

    text_payload = {
        "schema_version": 1,
        "house_id": str(metadata["house"]["id"]),
        "encoder": args.encoder,
        "embedding_strategy": "normalized_section_concat",
        "section_names": section_names,
        "base_embedding_dim": base_dim,
        "embedding_dim": int(embeddings.shape[1]),
        "encoder_max_seq_length": int(encoder.max_seq_length),
        "max_section_tokens": max(token_counts),
        "source_metadata": str(metadata_path),
        "association_source": str(metadata["house"].get("association_source", "unknown")),
        "sections": sections,
        "texts": texts,
    }
    rendered_json = json.dumps(text_payload, indent=2, ensure_ascii=True)
    text_sha256 = hashlib.sha256(rendered_json.encode("utf-8")).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        sensor_names=np.asarray(sensor_names),
        embeddings=embeddings,
        encoder=np.asarray([args.encoder]),
        embedding_strategy=np.asarray(["normalized_section_concat"]),
        section_names=np.asarray(section_names),
        base_embedding_dim=np.asarray([base_dim], dtype=np.int64),
        house_id=np.asarray([str(metadata["house"]["id"])]),
        text_sha256=np.asarray([text_sha256]),
    )
    rendered_path.write_text(rendered_json + "\n", encoding="utf-8")

    similarity = embeddings @ embeddings.T
    off_diagonal = similarity[~np.eye(len(sensor_names), dtype=bool)]
    print(f"metadata={metadata_path}")
    print(f"output={output_path}")
    print(f"rendered_texts={rendered_path}")
    print(f"encoder={args.encoder}")
    print(f"strategy=normalized_section_concat sections={section_names}")
    print(
        f"section_tokens=max:{max(token_counts)} "
        f"encoder_limit:{encoder.max_seq_length} truncated:0"
    )
    print(f"shape={embeddings.shape}")
    print(
        "off_diagonal_cosine="
        f"min:{off_diagonal.min():.4f} "
        f"mean:{off_diagonal.mean():.4f} "
        f"max:{off_diagonal.max():.4f}"
    )


if __name__ == "__main__":
    main()
