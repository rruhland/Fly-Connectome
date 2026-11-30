"""Verify every identical incoming delivery whose legal outcome changed across a 96-game course."""

from . import tt220_enduring_reuse as comparison
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_rally_witness import witness


def verify():
    parent = comparison.base.course.ROOT
    ordinary_train = parent / "live.json.gz"
    ordinary_test = parent / "exam.json.gz"
    root = comparison.ROOT
    stages = [
        ("practice", ordinary_train, i * 24, path)
        for i, path in enumerate(comparison.PREFIX + [root / "live.json.gz"])
    ]
    stages.append(("assessment", ordinary_test, 0, root / "exam.json.gz"))
    result = []
    for role, reference, offset, source in stages:
        a, b = _read(reference), _read(source)
        for i, row in enumerate(b["rows"]):
            c = b["cards"][i]
            old = a["rows"][offset + i]
            if a["cards"][offset + i] != c:
                raise ValueError("Mismatched game")
            legs = [r["placements"]["delivered"] for r in (old, row)]
            for j, (l, r) in enumerate(zip(*legs)):
                if (
                    not l["near_bounce"]
                    or l["near_bounce"] != r["near_bounce"]
                    or l["far_contact"] != r["far_contact"]
                    or l["near_landed"] == r["near_landed"]
                ):
                    continue
                p = {}
                for name, f, idx in (
                    ("ordinary", reference, offset + i),
                    ("reuse", source, i),
                ):
                    out = root / f"{role}-{offset + i + 1:02d}-{name}-proof.json"
                    if not out.exists():
                        witness(f, c["id"], out, False, idx)
                    w = _read(out)
                    if (
                        w["source_sha256"] != _hash(f)
                        or w["source_index"] != idx
                        or w["launches"] != 1
                        or w["clearance"]["penetration_samples"]
                    ):
                        raise ValueError("Incorrect replay receipt")
                    p[name] = dict(
                        own=w["own"],
                        opponent=w["opponent"],
                        samples=w["clearance"]["samples"],
                        witness=out.name,
                    )
                result.append(
                    dict(
                        stage=role,
                        position=offset + i + 1,
                        id=c["id"],
                        ball=j + 1,
                        paid=[l["near_landed"], r["near_landed"]],
                        answered=[len(v) > j + 1 for v in legs],
                        replays=p,
                    )
                )
    summary = _read(root / "results.json")
    for label, name in (("practice", "all_pairs"), ("assessment", "retained_pairs")):
        expected = summary[name]["shared"]["outcomes"]
        if sum(v["stage"] == label for v in result) != sum(
            expected.get(k, 0) for k in ("0_to_1", "1_to_0")
        ):
            raise ValueError("Missing native comparison")
    _write(root / "same-arrivals.json", dict(cases=result))


if __name__ == "__main__":
    verify()
