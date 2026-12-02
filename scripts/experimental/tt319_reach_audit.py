"""Independently replay every focused-credit game and locate its actual incoming balls."""
from argparse import ArgumentParser
from contextlib import nullcontext
from unittest.mock import patch

from . import tt307_physical_report as physical, tt319_focused_practice as study
from .tt4_transfer_trial import _hash, _read, _write


ROOT = study.ROOT / "reach"


def audit(role):
    doc = study.check(role)
    source = study.ROOT / (role + ".json.gz")
    result = ROOT / (role + ".json.gz")
    if result.exists() and _read(result)["source_sha256"] == _hash(source):
        return
    opponent_law = (patch.object(physical.opponent, "portfolio", study.prior.commission.menu)
                    if role != "ordinary" else nullcontext())
    with opponent_law, patch.object(physical.audit, "replay", physical.proof_replay):
        physical.audit.audit_file(source, result)
    replay = _read(result)
    if len(replay["games"]) != len(doc["cards"]):
        raise ValueError("Incomplete native replay")


def report():
    summary = {}
    poses = physical.calibration.calibration()
    for role in study.ROLES:
        d = study.check(role)
        replay = _read(ROOT / (role + ".json.gz"))
        if replay["source_sha256"] != _hash(study.ROOT / (role + ".json.gz")):
            raise ValueError("Replay predates its source")
        summary[role] = physical.summarize(d, replay["games"], poses)
    _write(ROOT / "summary.json", summary)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=(*study.ROLES, "report"))
    stage = p.parse_args().stage
    report() if stage == "report" else audit(stage)
