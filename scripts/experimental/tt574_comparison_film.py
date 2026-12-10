"""Replay the largest gain and loss after carrying only genuine fault updates."""
from unittest.mock import patch

from . import tt482_comparison_film as film, tt574_fault_only as course
from .tt4_transfer_trial import _read, _write, _hash


def main():
    score_path=course.ROOT/"fault-only-results.json"
    source=_read(score_path)
    examples=list(enumerate(source["rows"]))
    def advantage(example):
        _,r=example
        return r["score"]-r["frozen"]
    selected=[max(examples,key=advantage),min(examples,key=advantage)]
    records=[]
    sources=[]
    filmed=[]
    for i,row in selected:
        for key,label,path in (("frozen","base",course.public.file("frozen",i)),
                               ("score","trained",course.file("carried",i))):
            z=_read(path)
            lead=z["points"][:-1]
            if (not z["complete"] or any(p["reason"]!="no_playable_feed" or p["counted_times"] for p in lead)
                or z["returns"]!=row[key]):
                raise ValueError("Only complete actual single-point examples")
            q=z["points"][-1]
            if label=="base":filmed.append(q["card"]["id"])
            elif filmed[-1]!=q["card"]["id"]:raise ValueError("Different actual playable serve")
            records.append(dict(id=q["card"]["id"],role=label,value=z["returns"],
                points=[dict(card=q["card"],shot=q["shot"],game=q)]))
            sources.append(dict(start=row["id"],played=q["card"]["id"],omitted_identical_zero_credit_feeds=len(lead),role=label,source=str(path),sha256=_hash(path)))
    a=course.online.C.A
    movie=course.ROOT/"fault-learning-native.mp4"
    proof=course.ROOT/"fault-learning-film.json"
    with (a.S.C.speed.fast_court(), patch.object(film.study.c,"rival",a.S.C.NEAR.local.partner),
          patch.object(film.native.motor,"draw",a.DRAW)):
        film.render_pairs(records,filmed,movie,("Frozen learner","Learns from faults"),proof,_hash(score_path))
    _write(proof,dict(_read(proof),sources=sources,selection="Largest and smallest fault-only minus frozen scores "
        "over all 24 starts. Same physical launch per panel; comparison stops moving when its own point ends."))


if __name__ == "__main__":
    main()
