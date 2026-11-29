"""Physically reproduce every opposing legal outcome on a shared incoming ball in the fresh 48."""

from . import tt143_carry_the_teacher as study
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_rally_witness import witness
from .tt80_course_report import matched_subset


def verify(paths, cards, counts, directory, prefix="shared"):
    d = {k: _read(v) for k, v in paths.items()}
    out = []
    if any(v["cards"] != cards or len(v["rows"]) != len(cards) for v in d.values()):
        raise ValueError("Missing assigned games")
    for i, card in enumerate(cards):
        a, b = [v["rows"][i] for v in d.values()]
        match = matched_subset([a], [b])["outcomes"]
        if not match.get("0_to_1", 0) + match.get("1_to_0", 0):
            continue
        record = dict(id=card["id"], index=i + 1, matched=match, players={})
        for k, p in paths.items():
            target = directory / f"{prefix}-{i + 1:02}-{k}.json"
            witness(p, card["id"], target, False, i)
            v = _read(target)
            if v["launches"] != 1 or v["clearance"]["penetration_samples"]:
                raise ValueError("Physical witness failed")
            record["players"][k] = dict(
                own=v["own"],
                opponent=v["opponent"],
                cad=v["clearance"]["samples"],
                proof=_hash(target),
            )
        out.append(record)
    for key in ("0_to_1", "1_to_0"):
        if sum(r["matched"].get(key, 0) for r in out) != counts.get(key, 0):
            raise ValueError("Missing matched outcome")
    _write(directory / (prefix + "-rescues.json"), dict(cases=out, groups=counts))


def run():
    paths = {k: study.ROOT / (k + ".json.gz") for k in ("ordinary", "teacher")}
    cards = _read(study.PLAN)["practice"]
    counts = _read(study.ROOT / "fresh-report.json")["pairs"]["teacher_vs_ordinary"][
        "same_offers"
    ]["outcomes"]
    verify(paths, cards, counts, study.ROOT)


if __name__ == "__main__":
    run()
