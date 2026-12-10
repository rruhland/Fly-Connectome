"""Replay both sides of the largest gain and loss in the fixed 24-streak trial."""
import os

from . import tt462_streak_witness as judge
from . import tt527_shadow_replication as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def main():
    os.sched_setaffinity(0, {2})
    plan = study.check()
    results = _read(study.ROOT / "results.json")
    rows = results["rows"]
    pairs = {"gain": max(rows, key=lambda r: r["shadow"]-r["stock"]),
             "loss": min(rows, key=lambda r: r["shadow"]-r["stock"])}
    output = {}
    with study.prior.T.C.speed.fast_court(), judge.court(_read(study.prior.T.C.NEAR.source.PLAN)["ready"]) as (arena, cad):
        for name, row in pairs.items():
            case = {}
            for role in study.ROLES:
                source = study.ROOT / f"streak-{row['index']:02d}-{role}.json.gz"
                data = _read(source)
                count = 0
                points = []
                for i, point in enumerate(data["points"]):
                    card, shot = judge.required_serve(plan, row["index"], i)
                    if card != point["card"] or shot != point["shot"]:
                        raise ValueError("Changed enrolled serve")
                    with study.prior.T.C.NEAR.local.partner.enabled([]):
                        proof = judge.replay_point(arena, cad, point, role)
                    if not proof["clearance"]["clear"] or any(proof[k + "_sha256"] != digest_json(point[k])
                                                                for k in ("actions", "placements", "events")):
                        raise ValueError("Unverified physical arm trajectory")
                    count = judge.validate_record(proof, point, count)["closing"]
                    points.append(proof)
                if count != row[role]:
                    raise ValueError("Independent total disagrees")
                case[role] = dict(returns=count, source_sha256=_hash(source), points=points)
            output[name] = dict(id=row["id"], roles=case)
    _write(study.ROOT / "signed-replay.json", dict(protocol=_hash(study.PLAN), selected_after_scoring=True, pairs=output))
    print([(k, {r: v["returns"] for r, v in x["roles"].items()}) for k, x in output.items()])


if __name__ == "__main__":
    main()
