"""Replay every original course start and every paid mount practice opening."""
from pathlib import Path

from . import tt477_rubber_mount as experiment
from .tt4_transfer_trial import _hash, _read, _write


def main():
    plan = experiment.seal()
    data = _read(experiment.ROOT / "practice.json.gz")
    prior = _read(Path(plan["prior"]))["book"]
    probes = [
        dict(card=card, angle=0., group="old_course")
        for card in experiment.course.seal()["course"]
    ]
    probes.extend(row["spec"] for row in data["rows"] if row["won"] or row["before"]["opening"])
    experiment.M.worker([0])
    rows = []
    for spec in probes:
        roles = {}
        for name, book in (("prior", prior), ("updated", data["book"])):
            roles[name] = experiment.describe(experiment.play(spec, book))
        if roles["prior"]["first_bounce"] != roles["updated"]["first_bounce"]:
            raise ValueError("Retention pair received different openings")
        rows.append(dict(spec=spec, roles=roles))
    _write(experiment.ROOT / "retention.json.gz", dict(checkpoint=_hash(experiment.ROOT / "practice.json.gz"), rows=rows))


if __name__ == "__main__":
    main()
