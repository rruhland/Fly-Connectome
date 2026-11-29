"""Verify the same-arrival effect of turning off outcome lookup at evaluation."""

from . import tt218_reuse_components as trial
from .tt4_transfer_trial import _read, _write, _hash
from .tt39_rally_witness import witness


def main():
    sources = (trial.ROOT / "masked.json.gz", trial.exam.ROOT / "reuse.json.gz")
    docs = [_read(p) for p in sources]
    cards = _read(trial.PLAN)["assessment"]
    results = []
    for i, card in enumerate(cards):
        both = [d["rows"][i] for d in docs]
        deliveries = [r["placements"]["delivered"] for r in both]
        for j, (a, b) in enumerate(zip(*deliveries)):
            if (
                not a["near_bounce"]
                or a["near_bounce"] != b["near_bounce"]
                or a["far_contact"] != b["far_contact"]
                or a["near_landed"] == b["near_landed"]
            ):
                continue
            proof = {}
            for source, group in zip(sources, ("masked", "all")):
                out = trial.ROOT / f"same-{card['id']}-{group}.json"
                witness(source, card["id"], out, False, i)
                w = _read(out)
                if w["clearance"]["penetration_samples"] or w["launches"] != 1:
                    raise ValueError("Invalid native replay")
                proof[group] = dict(
                    own=w["own"],
                    opponent=w["opponent"],
                    samples=w["clearance"]["samples"],
                    file=out.name,
                    sha256=_hash(out),
                )
            results.append(
                dict(
                    release=card["id"],
                    arrival=j + 1,
                    paid=[x["near_landed"] for x in (a, b)],
                    answered=[len(v) > j + 1 for v in deliveries],
                    proof=proof,
                )
            )
    _write(
        trial.ROOT / "same-arrival.json",
        dict(assignment=_hash(trial.PLAN), differences=results),
    )


if __name__ == "__main__":
    main()
