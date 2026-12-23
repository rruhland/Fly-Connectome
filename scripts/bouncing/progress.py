"""Recent camera outcomes per arm and table prior. Never an input to the motor."""
import json
from pathlib import Path

from .checkpoint import atomic


def recent(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = json.loads(path.read_bytes())
    if not isinstance(rows,list) or len(rows)>5:
        raise ValueError("Invalid drop history")
    return rows


def append(path,record):
    """Summarize a completed numeric record only after the checkpoint flush."""
    record = Path(record)
    data = json.loads(record.read_bytes())
    stats = data["summary"]
    if stats["demo"] is not False or stats["role"] not in ("pan","sweep"):
        raise ValueError("Expected a physical Ready record")
    rows = recent(path)
    key = int(record.stem)
    if rows and key==rows[-1]["drop"]:
        return rows
    if rows and key<rows[-1]["drop"]:
        raise ValueError("Out of order drop history")
    optical = data.get("optical")
    heights = optical["rise_mm"] if optical is not None else None
    rows.append(dict(drop=key,role=stats["role"],start=stats.get("starting_updates",0),
                     end=stats["updates"],rises=None if heights is None else len(heights),
                     band=None if heights is None else sum(120<=h<=200 for h in heights)))
    rows = rows[-5:]
    with atomic(path) as output:
        output.write(json.dumps(rows,allow_nan=False).encode())
    return rows


def describe(rows,comparison):
    group = "Fresh" if comparison else "Main"
    if not rows:
        return f"{group}    ·    Waiting for a completed drop"
    counts = "   /   ".join("?" if r["rises"] is None else str(r["rises"]) for r in rows)
    return f"{group}    ·    Recent camera rises, oldest first    {counts}"
