"""Task-level configuration helpers for event-query datasets."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Any, Mapping

from .dataset import QueryConfig


MANY_TO_MANY_ALIASES = {"many_to_many", "m2m"}
MANY_TO_ONE_ALIASES = {"many_to_one", "m2o"}
ONE_TO_ONE_ALIASES = {"one_to_one", "o2o", "single_to_single"}
RESERVED_MODES = {
    "one_to_many",
    "o2m",
    "single_to_many",
}
SUPPORTED_MODES = MANY_TO_MANY_ALIASES | MANY_TO_ONE_ALIASES | ONE_TO_ONE_ALIASES


def _normalize_task_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    raw = cfg.get("task")
    if raw is None:
        return {}
    if isinstance(raw, str):
        return {"mode": raw}
    if not isinstance(raw, Mapping):
        raise TypeError("task must be a mapping, string, or null")
    return dict(raw)


def _normalize_mode(mode: Any) -> str:
    return str(mode or "many_to_many").strip().lower().replace("-", "_")


def _normalize_group_key(value: Any):
    if value is None:
        return None
    value = str(value).strip()
    if value.lower() in {"", "none", "null"}:
        return None
    return value


def _normalize_sensor_list(value: Any, field_name: str) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        raw_items: Iterable[Any] = value.split(",")
    elif isinstance(value, Iterable):
        raw_items = value
    else:
        raise TypeError(f"{field_name} must be a string, sequence, or null")

    sensors: list[str] = []
    seen = set()
    for item in raw_items:
        sensor = str(item).strip()
        if not sensor:
            continue
        if sensor not in seen:
            sensors.append(sensor)
            seen.add(sensor)
    return sensors or None


def _task_sensor_pool(task_cfg: Mapping[str, Any], query_cfg: QueryConfig) -> list[str] | None:
    for key in ("selected_sensors", "sensors", "devices"):
        if key in task_cfg:
            return _normalize_sensor_list(task_cfg.get(key), f"task.{key}")

    # Backward-compatible convenience: if a task config is added to an existing
    # legacy config, treat query_config.context_sensors as the selected pool.
    if query_cfg.context_sensors:
        return list(query_cfg.context_sensors)
    if query_cfg.query_sensors:
        return list(query_cfg.query_sensors)
    return None


def _target_sensor(task_cfg: Mapping[str, Any]) -> str:
    for key in ("target_sensor", "target", "sensor"):
        if key in task_cfg:
            sensor = str(task_cfg.get(key)).strip()
            if sensor:
                return sensor
    raise ValueError("task.mode='m2o'/'o2o' requires task.target_sensor")


def _resolve_group_key(task_cfg: Mapping[str, Any], query_cfg: QueryConfig):
    if "group_key" in task_cfg:
        return _normalize_group_key(task_cfg.get("group_key"))
    if bool(task_cfg.get("isolate_by_house", False)):
        return "house"
    return query_cfg.group_key


def apply_task_config(cfg: Mapping[str, Any], query_cfg: QueryConfig) -> QueryConfig:
    """Return a QueryConfig with task-level settings applied.

    Legacy configs that omit ``task`` keep their existing ``query_config`` behavior.

    ``many_to_one`` and ``one_to_one`` use ``task.target_sensor``. Their
    ``selected_sensors``/``sensors``/``devices`` pool defines the M2M device set
    that anchors are selected from before query/context are narrowed to the
    target device.
    """

    task_cfg = _normalize_task_cfg(cfg)
    if not task_cfg:
        return query_cfg

    mode = _normalize_mode(task_cfg.get("mode"))
    if mode in RESERVED_MODES:
        raise NotImplementedError(
            f"task.mode={mode!r} is reserved but not implemented yet. "
            "Currently supported event-query task modes are "
            "'many_to_many', 'many_to_one', and 'one_to_one'."
        )
    if mode not in SUPPORTED_MODES:
        supported = sorted(SUPPORTED_MODES | RESERVED_MODES)
        raise ValueError(f"Unsupported task.mode={mode!r}. Known modes: {supported}")

    group_key = _resolve_group_key(task_cfg, query_cfg)

    if query_cfg.context_sensors:
        if mode in MANY_TO_MANY_ALIASES:
            raise ValueError(
                "task.mode='many_to_many' means context_sensors=ALL; "
                "remove query_config.context_sensors or do not set task.mode."
            )
    if query_cfg.query_sensors:
        if mode in MANY_TO_MANY_ALIASES:
            raise ValueError(
                "task.mode='many_to_many' means query_sensors=ALL; "
                "remove query_config.query_sensors or do not set task.mode."
            )
    if query_cfg.anchor_context_sensors and mode in MANY_TO_MANY_ALIASES:
        raise ValueError(
            "task.mode='many_to_many' means anchor_context_sensors=ALL; "
            "remove query_config.anchor_context_sensors or do not set task.mode."
        )

    if mode in MANY_TO_MANY_ALIASES:
        return replace(
            query_cfg,
            context_sensors=None,
            query_sensors=None,
            anchor_context_sensors=None,
            group_key=group_key,
        )

    target = _target_sensor(task_cfg)
    selected_sensors = _task_sensor_pool(task_cfg, query_cfg)
    if selected_sensors is not None and target not in set(selected_sensors):
        raise ValueError(
            f"task.target_sensor={target!r} is not in selected_sensors={selected_sensors!r}"
        )

    if mode in MANY_TO_ONE_ALIASES:
        return replace(
            query_cfg,
            context_sensors=selected_sensors,
            query_sensors=[target],
            anchor_context_sensors=selected_sensors,
            group_key=group_key,
        )

    return replace(
        query_cfg,
        context_sensors=[target],
        query_sensors=[target],
        anchor_context_sensors=selected_sensors if selected_sensors is not None else [],
        group_key=group_key,
    )
