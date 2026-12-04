"""Independently reissue TT502's exact newly paid openings, if any."""

from . import tt502_alternative_held as held
from .tt4_transfer_trial import _hash, _read, _write


def prove():
    rows = [r for r in held.compare() if r["exact_prefix"] and
            r["exact_prefix"][0]["legal"] == [False, True]]
    if not rows:
        return
    setup = _read(held.study.base.source.PLAN)
    out = []
    with held.witness.court(setup["ready"]) as (arena, cad):
        for r in rows:
            reports = {}
            for role in held.ROLES:
                stream = _read(held.path(r["index"],role))
                with held.study.base.local.partner.enabled([]):
                    proof = held.witness.replay_point(arena,cad,stream["points"][0],role)
                if not proof["clearance"]["clear"] or proof["stats"]["near"]!=len(stream["points"][0]["counted_times"]):
                    raise ValueError("Signed opening proof disagrees")
                reports[role] = proof
            out.append(dict(id=r["id"], roles=reports))
    _write(held.study.ROOT/"fixed-alternative-exact-openings.json",
           dict(plan=_hash(held.PLAN), openings=out))


if __name__=="__main__":
    prove()
