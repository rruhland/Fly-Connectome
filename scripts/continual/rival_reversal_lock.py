"""CL2034. Seal development inputs and decisions before reading the transfer archive."""
import json
from pathlib import Path

from .rival_reversal_score import DEV, ROOT, arm, pins

LOCK = ROOT / "lock.json"
TARGET = "artifacts/cl2028_rival_fresh/carry"
METHOD = ("All historical CL2028 carry rejoin cases, excluding pending renewal from action. "
          "Use the prior from CL1979 with fresh online history. Same public demand and "
          "fixed selected direction. No refit or selection. Score all comparisons as in PROTOCOL.md.")


def decision():
    d = json.loads(DEV.read_bytes())
    if not d["transfer_allowed"]:
        raise ValueError("Development rule stopped before transfer")
    assert pins(d["pins"]) == d["pins"]
    files = {DEV, *map(Path, d["pins"]), Path(__file__)}
    for panel in ("earlier", "next"):
        path = ROOT / f"reissue-{panel}.json"
        evidence = json.loads(path.read_bytes())
        assert pins(evidence["pins"]) == evidence["pins"]
        files.update([path, *map(Path, evidence["pins"])])
    return dict(target=TARGET, method=METHOD, roles=list(arm.ROLES), selected=d["selected"],
                acquired=d["practice"], pins=pins(files))


def check(files):
    saved = json.loads(LOCK.read_bytes())
    if saved != decision():
        raise ValueError("Changed transfer lock")
    files.update([LOCK, *map(Path, saved["pins"])])


if __name__ == "__main__":
    assert __debug__ and not (ROOT / "carry.json.gz").exists()
    frozen = decision()
    with LOCK.open("x") as f:
        json.dump(frozen, f, sort_keys=True, indent=2)
        f.write("\n")
    check(set())
    print(pins([LOCK]))
