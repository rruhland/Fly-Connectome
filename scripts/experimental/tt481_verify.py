"""Reissue the longest baseline streak and a won point with the same physical opponent."""
from . import tt481_baseline_streaks as study
from .tt4_transfer_trial import _hash, _read, _write


def main():
    plan = study.seal()
    rows = _read(study.ROOT / "results.json")["rows"]
    selections = [max(range(len(rows)), key=lambda i: rows[i]["scored"]),
                  next(i for i, r in enumerate(rows) if "opponent_miss" in r["endings"])]
    certificates = []
    ready = _read(study.match.motor.T.b.SOURCE)["ready"]
    with study.referee.court(ready) as (arena, clearance):
        for i in dict.fromkeys(selections):
            data = _read(study.ROOT / f"streak-{i:02d}.json.gz")
            study.match.verify_stream(data, plan, i)
            count = 0
            records = []
            for j, point in enumerate(data["points"]):
                card, shot = study.referee.required_serve(plan, i, j)
                if card != point["card"] or shot != point["shot"]:
                    raise ValueError("Independent service schedule differs")
                with study.panel.partner.enabled([]):
                    proof = study.referee.replay_point(arena, clearance, point, "TT458 with TT478")
                receipt = study.referee.validate_record(proof, point, count)
                if not proof["clearance"]["clear"]:
                    raise ValueError("Court clearance failed")
                count = receipt["closing"]
                records.append(proof)
            if count != rows[i]["scored"]:
                raise ValueError("Independent native score differs")
            certificates.append(dict(stream=i, start=rows[i]["start"], count=count, points=records))
    _write(study.ROOT / "native-check.json", dict(plan_sha256=_hash(study.PLAN), proofs=certificates))


if __name__=="__main__":
    main()
