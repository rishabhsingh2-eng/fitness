"""Local JSON storage and LangChain tools for fitness plans."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain.tools import tool


def _storage_path() -> Path:
    """Return configured plan-store path, defaulting to data/plans.json."""
    configured_path = os.getenv("FITMATE_PLAN_STORE")
    if configured_path:
        return Path(configured_path)
    return Path(__file__).resolve().parents[1] / "data" / "plans.json"


def _load_records() -> list[dict[str, Any]]:
    path = _storage_path()
    if not path.exists():
        return []

    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read plan storage at {path}: {exc}") from exc

    if not isinstance(content, dict) or not isinstance(content.get("plans"), list):
        raise ValueError("Plan storage must contain a JSON object with a 'plans' list.")
    return content["plans"]


# REVIEW (Arko Sengupta): Good: atomic write via temp file + replace. But there is no file locking -
#   two Streamlit sessions saving at once means last write wins and a plan is lost. Use SQLite.
#   Records also have no owner/user_id, so every user can read/modify/delete every plan.
def _save_records(records: list[dict[str, Any]]) -> None:
    path = _storage_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps({"plans": records}, indent=2, ensure_ascii=False)
    try:
        temp_path.write_text(payload, encoding="utf-8")
        temp_path.replace(path)
    except OSError as exc:
        raise ValueError(f"Could not write plan storage at {path}: {exc}") from exc


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_saved_plan_metadata() -> list[dict[str, str]]:
    """List saved plan IDs and timestamps without returning their private content."""
    metadata = []
    for record in _load_records():
        metadata.append(
            {
                "id": str(record.get("id", "")),
                "created_at": str(record.get("created_at", "")),
                "updated_at": str(record.get("updated_at", "")),
            }
        )
    return metadata


@tool
def read_plan_data(plan_id: str) -> str:
    """Fetch one saved fitness plan by its UUID plan ID from local JSON storage."""
    for record in _load_records():
        if record.get("id") == plan_id:
            return json.dumps(record, ensure_ascii=False)
    return f"No fitness plan was found for plan ID: {plan_id}"


@tool
def save_plan_data(plan_data: str) -> str:
    """Save a complete new fitness plan to local JSON storage and assign it a UUID."""
    if not plan_data.strip():
        return "Plan data cannot be empty."

    record = {
        "id": str(uuid4()),
        "data": {"plan": plan_data},
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
    }
    records = _load_records()
    records.append(record)
    _save_records(records)
    return json.dumps(record, ensure_ascii=False)


@tool
def update_plan_data(plan_id: str, updates_json: str) -> str:
    """Update selected fields of a saved plan by UUID using a JSON object of changed fields."""
    try:
        updates = json.loads(updates_json)
    except json.JSONDecodeError as exc:
        return f"Updates must be valid JSON: {exc}"

    if not isinstance(updates, dict) or not updates:
        return "Updates must be a non-empty JSON object of fields to change."
    if {"id", "created_at"}.intersection(updates):
        return "Plan ID and creation timestamp cannot be changed."

    records = _load_records()
    for record in records:
        if record.get("id") == plan_id:
            data = record.setdefault("data", {})
            if not isinstance(data, dict):
                return "Stored plan data is invalid and cannot be updated."
            # REVIEW (Arko Sengupta): Arbitrary keys from LLM-generated JSON are merged into stored
            #   data without schema validation.
            data.update(updates)
            record["updated_at"] = _utc_now()
            _save_records(records)
            return json.dumps(record, ensure_ascii=False)

    return f"No fitness plan was found for plan ID: {plan_id}"

@tool
def delete_plan_data(plan_id: str) -> str:
    """Delete one saved plan using its ID."""
    records = _load_records()

    remaining_records = [
        record for record in records
        if record.get("id") != plan_id
    ]

    if len(remaining_records) == len(records):
        return f"No plan matches the plan ID you provided: {plan_id}"

    _save_records(remaining_records)
    return f"Plan deleted successfully. Plan ID: {plan_id}"