"""Verify a named complete TT494 point and both policy tapes without running either arm."""
from argparse import ArgumentParser

from . import tt462_streak_witness as witness
from . import tt494_issued_correction as study
from .tt4_transfer_trial import _hash, _read, _write


def verify(release):
    plan = study.protocol()
    card = next(c for c in plan["held"] if c["id"] == release)
    proofs = {}
    sentinel = _read(study.ROOT/"sentinel-before.json")
    if not all(sentinel["parity"].values()):
        raise ValueError("Unqualified reset")
    with witness.court(_read(study.base.source.PLAN)["ready"]) as (arena,cad):
        for role in ("residual","issued"):
            path = study.ROOT/f"held-{release}-{role}.json.gz"
            point = _read(path)
            if point["plan"] != _hash(study.PLAN) or point["card"] != card:
                raise ValueError("Taped point is outside the registered protocol")
            row = dict(card=card,shot=plan["shots"][str(release)],actions=point["commands"],
                       events=point["events"],placements=point["placements"])
            with study.base.local.partner.enabled([]):
                proof = witness.replay_point(arena,cad,row,role)
            if not proof["clearance"]["clear"] or proof["stats"]["near"] != point["summary"]["legal"]:
                raise ValueError("Reissued point disagreed")
            proofs[role] = dict(tape=_hash(path),proof=proof)
    _write(study.ROOT/f"native-{release}.json",dict(id=release,plan=_hash(study.PLAN),roles=proofs))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("id",type=int)
    verify(p.parse_args().id)
