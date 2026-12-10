"""Independently reissue the largest fault-only improvement and its frozen control."""
from pathlib import Path
from unittest.mock import patch

from . import tt571_online_replay as proof, tt574_fault_only as trial
from .tt4_transfer_trial import _read, _write, _hash


def main():
    results = _read(trial.ROOT / "fault-only-results.json")
    index, row = max(enumerate(results["rows"]), key=lambda x:x[1]["score"]-x[1]["frozen"])
    sources = {"frozen":trial.public.file("frozen",index),"fault_only":trial.file("carried",index)}
    data = {k:_read(f) for k,f in sources.items()}
    cue = proof.same_opportunity(data["frozen"],data["fault_only"],_read(trial.PLAN)["seed"])
    cue["frozen"] = cue.pop("reset")
    cue["fault_only"] = cue.pop("carried")
    a = trial.online.C.A
    ready = _read(a.S.C.NEAR.source.PLAN)["ready"]
    verification = {}
    with (a.S.C.speed.fast_court(), proof.W.court(ready) as (court, cad),
          a.S.C.NEAR.local.partner.enabled([]), patch.object(a.S.M.C.core, "draw", a.DRAW)):
        for role, tape in data.items():
            closing = 0
            checks = []
            for point in tape["points"]:
                z = proof.W.replay_point(court, cad, point, role)
                closing = proof.W.validate_record(z, point, closing)["closing"]
                if not z["clearance"]["clear"]:
                    raise ValueError("CAD collision in signed replay")
                checks.append(z)
            if closing != tape["returns"]:
                raise ValueError("Native score mismatch")
            verification[role] = dict(score=closing, source_sha256=_hash(sources[role]), points=checks)
    out = dict(protocol=_hash(trial.PLAN), id=row["id"], index=index, prior_fault_updates=data["fault_only"]["start"]["used"],
               source_only="No vision or running near learner in signed replay.", cue=cue, verification=verification)
    _write(trial.ROOT / "fault-only-native-witness.json.gz", out)
    print(row["id"], out["prior_fault_updates"], cue["first_issued_separation"],cue["frozen"]["mode"],
          cue["fault_only"]["mode"], {k:v["score"] for k,v in verification.items()})


if __name__ == "__main__":
    main()
