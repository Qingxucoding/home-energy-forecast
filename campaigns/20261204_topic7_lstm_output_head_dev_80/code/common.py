"""Frozen data contracts for the matched H36 development experiment."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
ROOT = CAMPAIGN.parents[1]
ARMS = ("direct", "factorized")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(path, checksum):
    actual = digest(path)
    if actual != checksum:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}, expected {checksum}")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def event(path, name, **fields):
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(dict(event=name, utc=now(), **fields), ensure_ascii=False, allow_nan=False) + "\n")


def protocol():
    registration = read(CAMPAIGN / "registration.json")
    for member, checksum in registration["files"].items():
        verify(CAMPAIGN / member, checksum)
    settings = read(CAMPAIGN / "protocol_v1.json")
    assert settings["stage"] == "development" and settings["independent_scores"] == 0
    assert tuple(settings["seeds"]) == (17, 29, 43)
    houses = [house for panel in settings["panels"] for house in panel]
    assert len(houses) == len(set(houses)) == 16 and houses == list(settings["plan"])
    assert all(set(item["bounds"]) == {"start_inclusive", "train_end_exclusive", "validation_end_exclusive"}
               for item in settings["plan"].values())
    return settings


def bound_archives(settings):
    base = ROOT / settings["control_campaign"]
    if not (base / "calibration_0").is_dir():
        base = ROOT / settings["local_control_mirror"] / settings["control_campaign"]
    verify(base / "protocol_v1.json", settings["control_protocol_sha256"])
    return base


def control_path(settings, base, house):
    record = settings["inputs"][house]
    phase = base / record["control_shard"]
    score_registry = read(verify(phase / "score_commit.json", record["control_score_commit"]))
    member = f"scores/{house}.npz"
    return verify(phase / member, score_registry["files"][member])

