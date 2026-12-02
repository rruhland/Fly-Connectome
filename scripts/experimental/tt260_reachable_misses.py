"""Explain reachable misses without refitting or changing either frozen TT260 player."""
from collections import Counter
from contextlib import closing

from . import tt258_receive_contract as phys
from . import tt260_reachable_transfer as pilot
from .tt4_transfer_trial import _hash, _write
from .tt54_training_speedups import enabled

OUTPUT=pilot.ROOT/"misses.json"


def control_counts(row):
    p=row["placements"]
    offers=p["delivered"]
    categories=Counter()
    for k,ready in enumerate(offers):
        name="opening" if k==0 else "later"
        c="paid" if ready["near_landed"] else "touched_no_pay" if ready["near_contact"] else "untouched"
        categories[f"{name}/{c}"]+=1
    for request in phys.attempts(row):
        capped=(row["tt243"]["stop"]=="return_cap" and request["leg"]>=len(offers))
        categories["far/"+("cutoff_censored" if capped else request["kind"])]+=1
    if not offers:
        categories["no_legal_opening"]+=1
    return categories


def run():
    p,docs=pilot.documents()
    if not all(len(d["rows"])==pilot.N for d in docs.values()) or len(docs)!=2:
        raise ValueError("Miss inspection waits for complete frozen cohorts")
    report={}
    candidates={}
    for a,d in docs.items():
        rows=d["rows"]
        report[a]=dict(total=dict(sum((control_counts(r) for r in rows),Counter())),
                       source=_hash(pilot.ROOT/(a+".json.gz")))
        # One shortest untouched and one shortest contact-to-pay failure across
        # the two arms are enough for mechanism inspection. No extra learner or
        # policy attempt is launched and this is not an unbiased performance sample.
        for i,r in enumerate(rows):
            for o in r["placements"]["delivered"]:
                if o["near_landed"]:
                    continue
                k="touched_no_pay" if o["near_contact"] else "untouched"
                info=(len(r["actions"]),i,a,o["leg"])
                if k not in candidates or info<candidates[k]:
                    candidates[k]=info
    details={}
    for k,(_,i,a,j) in sorted(candidates.items()):
        d=docs[a]
        r=d["rows"][i]
        c=d["cards"][i]
        with enabled(),pilot.bench.centered(d["ready"]),closing(pilot.opp.arena()) as world:
            reached=phys.native_receives(world,c,r)
            measures=phys.classify(reached,r,phys.StockReach(world.model),pilot.opp.load_atlas().screen,
                                   receiving_goals=True)
        native=measures[j]
        cached=r["placements"]["delivered"][j]
        hit=cached["near_contact"]
        ricochet=None if hit is None else next((e for e in r["events"] if e["kind"]=="separation"
                        and e.get("collider")=="learner_racket" and e["time"]>=hit["time"]),None)
        details[k]=dict(age=a,id=c["id"],leg=j,full_point_headless_exact=True,
                        actual=native,referee_end=r["events"][-1],departure=ricochet)
    _write(OUTPUT,dict(protocol=_hash(pilot.PLAN),group_counts=report,diagnostic_shortest=details))
    print("TT260 miss families",report,{k:[v["age"],v["id"],v["leg"],v["actual"]["kind"]] for k,v in details.items()},flush=True)


if __name__=="__main__":
    run()
