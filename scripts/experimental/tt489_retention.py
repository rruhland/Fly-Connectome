"""Restore the original opponent to recheck the 24 TT458 retention points."""
from contextlib import nullcontext
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

from . import tt489_direct_streaks as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

PROOF=study.ROOT/"retention"


def run(core=1):
    study.seal()
    source=study.student.source
    archive=source.direct.ROOT/"old-games.json.gz"
    old={r["id"]:r for r in _read(archive)["rows"]}
    source.motor.worker([core])
    jobs=source.direct.jobs("old")
    PROOF.mkdir(exist_ok=True)
    rows=[]
    with patch.object(source,"far",SimpleNamespace(enabled=lambda log:nullcontext())):
        for idx,(c,shot,_,_) in enumerate(jobs):
            original=old[c["id"]]["after"]
            out=dict(id=c["id"],direct=original["grade"]["own"])
            if idx in (0,len(jobs)-1):
                r=source.run_one((c,shot,"direct"))["record"]
                if (digest_json(r["actions"])!=original["actions"] or digest_json(r["events"])!=original["events"]):
                    raise ValueError("Original direct controller did not reproduce the archived court")
            for role in ("raw","residual"):
                path=PROOF/f"{idx:02d}-{role}.json.gz"
                if not path.exists():
                    with patch.object(study.student.local.court.actor,"Player",study.student.Player):
                        r=study.student.local.court.native(c,shot,role)
                    rec=r["record"]
                    _write(path,dict(card=c,source_sha256=_hash(archive),plan=_hash(study.PLAN),
                                     score=r["summary"],events=rec["events"],actions=rec["actions"],placements=rec["placements"]))
                new=_read(path)
                if new["card"]!=c or new["plan"]!=_hash(study.PLAN):raise ValueError("Stale retention point")
                score=study.native.native_stats(new["events"])
                if score["near"]!=new["score"]["legal"]:raise ValueError("Independent retention count disagrees")
                out[role]=score["near"]
            rows.append(out)
    by_role={}
    for role in ("direct","raw","residual"):
        v=[r[role] for r in rows]
        by_role[role]=dict(total=sum(v),median=median(v),zero=v.count(0),best=max(v),
                           shorter_than_incumbent=sum(r[role]<r["direct"] for r in rows))
    _write(PROOF/"results.json",dict(rows=rows,roles=by_role,archive_sha256=_hash(archive)))


if __name__=="__main__":
    run()
