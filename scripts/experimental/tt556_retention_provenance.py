"""Separate earlier paid controls that appeared in TT553 practice from unrelated controls."""
from statistics import median
from . import tt556_relative_replication as D
from .tt4_transfer_trial import _read, _write, _hash

OUT=D.ROOT/"retention-provenance.json"


def report():
    d=_read(D.RESULT);m=_read(D.F.TRAIN)
    lessons={r["id"]:r["value"]for r in m["lessons"]}
    for r in d["retention"]["rows"]:
        r["source_seen_in_fitted_lesson_bank"]=r["id"] in lessons
        r["fitted_lesson_value"]=lessons.get(r["id"])
    groups={}
    for name in ("source_seen","source_absent"):
        A=[r for r in d["retention"]["rows"]if r["source_seen_in_fitted_lesson_bank"]==(name=="source_seen")]
        got=[r for r in A if None not in r["scores"]]
        stats=lambda j:dict(total=sum(r["scores"][j]for r in got),median=median(r["scores"][j]for r in got),
                            zeros=sum(r["scores"][j]==0 for r in got))
        groups[name]=dict(n_assigned=len(A),complete=len(got),ids=[r["id"]for r in A],
                         stock=stats(0),learner=stats(1),paired=D.compare(A,"retention"))
    _write(OUT,dict(source_score_sha256=_hash(D.RESULT),frozen_lesson_sha256=_hash(D.F.TRAIN),
        groups=groups,known_sources=[{k:r[k]for k in ("id","scores","fitted_lesson_value")}for r in d["retention"]["rows"]if r["source_seen_in_fitted_lesson_bank"]]))


if __name__=="__main__":
    report()
