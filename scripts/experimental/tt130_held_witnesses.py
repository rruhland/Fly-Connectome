"""Independently reproduce the largest held gain and loss, breaking ties by assignment order."""

from . import tt130_search_transfer as study
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_rally_witness import witness


def run():
    paths = (
        study.standard.output("post288"),
        study.ROOT / "ordinary-after-search.json.gz",
    )
    docs = [_read(p) for p in paths]
    cards = _read(study.PLAN)["assessment"]
    if any(d["cards"] != cards or len(d["rows"]) != 24 for d in docs):
        raise ValueError("Incomplete matched assessment")
    deltas = [
        b["score"]["learner"] - a["score"]["learner"]
        for a, b in zip(*(d["rows"] for d in docs), strict=True)
    ]
    evidence = []
    for name, delta in [("gain", max(deltas)), ("loss", min(deltas))]:
        i = deltas.index(delta)
        c = cards[i]
        pair = [d["rows"][i] for d in docs]
        matching = study.pilot.compare(*pair)
        item = dict(
            id=c["id"], assignment=i + 1, delta=delta, matched=matching, players={}
        )
        for kind, r, d, p in zip(
            ("ordinary", "taught"), pair, docs, paths, strict=True
        ):
            prefix = f"held-{name}-{kind}"
            tape = study.ROOT / (prefix + "-source.json.gz")
            out = study.ROOT / (prefix + ".json")
            _write(
                tape,
                dict(
                    cards=[c], ready=d["ready"], rows=[r], source=_hash(p), position=i
                ),
            )
            witness(tape, c["id"], out, False, 0)
            proof = _read(out)
            if proof["launches"] != 1 or proof["clearance"]["penetration_samples"]:
                raise ValueError("Failed to reproduce continuous original fixture")
            item["players"][kind] = dict(
                own=r["score"]["learner"],
                opponent=r["score"]["opponent"],
                controls=len(r["actions"]),
                cad_samples=proof["clearance"]["samples"],
                proof=_hash(out),
            )
        divergence = next(
            (
                t
                for t, (u, v) in enumerate(zip(pair[0]["actions"], pair[1]["actions"]))
                if u != v
            ),
            None,
        )
        item["first_different_command"] = divergence
        evidence.append(item)
    _write(
        study.ROOT / "extremes.json",
        dict(
            selection="Largest gain and largest loss among all 24. Original assignment order breaks ties.",
            pairs=evidence,
        ),
    )


if __name__ == "__main__":
    run()
