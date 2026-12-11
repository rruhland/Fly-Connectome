"""Reuse a physically issued point only when the other online actor chooses the identical control law."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import tt592_live_continuation as study
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt593_shared_points")
FIELDS = ("card","shot","point_index","opening_count","closing_count","actions","events","placements",
          "visit","settled","motor","terminal","reason","counted_times","offers")


class PointCache:
    """One controller lookup can change actuation per point. Its weights and court are pinned externally."""
    def __init__(self, archive, protocol):
        if archive["protocol"]!=protocol or not archive["complete"]:
            raise ValueError("Source must be a complete run with the same court, learner code and motor bank")
        self.points={self.key(p["card"],p["shot"],p["point_index"],p["opening_count"]):p for p in archive["points"]}

    @staticmethod
    def key(card,shot,point,count):
        return digest_json([card,shot,point,count])

    def try_point(self,card,shot,n,count,memory,tickets,visits):
        source=self.points.get(self.key(card,shot,n,count))
        if source is None or source["reason"]=="timeout":
            return None
        before=source["visit"]
        result=copy(source)
        if before is not None:
            explore,key=tickets[min(visits,len(tickets)-1)]
            arm,choice=memory.choose(np.asarray(before["public"]),bool(explore),key)
            if arm!=before["arm"]:
                return None
            result["visit"]=dict(before,choice=choice)
            if source["settled"] is not None:
                result["settled"]=dict(source["settled"],choice=choice)
        # The physics came from the original run. Keep its cost explicitly and
        # leave the elapsed cost of this lookup to the commissioning meter.
        result["reuse_origin_cpu_s"]=result["point_cpu_s"]
        result["point_cpu_s"]=0.
        result["point_wall_s"]=0.
        return result


def verify(core,n):
    ROOT.mkdir(exist_ok=True)
    plan=study.check()
    protocol=_hash(study.PLAN)
    bank=_read(study.BANK)
    study.B.S.C.worker([core])
    memory=[]
    log=[]
    cpu=process_time()
    wall=perf_counter()
    for i in range(n):
        refpath=study.output("live",i,"reset")
        reference=_read(refpath)
        store=PointCache(reference,protocol)
        ledger=study.B.Memory(bank,memory)
        initial=digest_json(memory)
        tickets=plan["tickets"][i]
        actual=[]
        count=visits=0
        reused=[]
        while True:
            j=len(actual)
            card,shot=study.B.S.match.serve(plan["deck"],i,j)
            point=store.try_point(card,shot,j,count,ledger,tickets,visits)
            reused.append(point is not None)
            if point is None:
                point=study.B.point(card,shot,j,count,ledger,tickets,visits)
            actual.append(point)
            if point["reason"]=="timeout":
                raise ValueError("Unresolved streak")
            count=point["closing_count"]
            visits+=int(point["visit"] is not None)
            if point["settled"] is not None:
                ledger.live.append(dict(point["settled"],stream=i))
            if point["reason"]=="arm_fault":
                break
        memory=ledger.live
        # The independently played target is opened only after this candidate's entire streak ends.
        independent=_read(study.output("live",i,"carry"))
        if independent["starts"]!=initial or len(actual)!=len(independent["points"]):
            raise ValueError("Carried history or point enrollment diverged")
        for left,right in zip(actual,independent["points"],strict=True):
            for k in FIELDS:
                if digest_json(left[k])!=digest_json(right[k]):
                    raise ValueError(f"Independently issued {k} differs for start {i}, point {right['point_index']}")
        if count!=independent["returns"] or not independent["complete"]:
            raise ValueError("Final independently played streak differs")
        log.append(dict(index=i,returns=count,reused=reused,native_target_cpu_s=sum(q["point_cpu_s"] for q in independent["points"]),
                        native_reset_cpu_s=sum(q["point_cpu_s"] for q in reference["points"]),original_source=_hash(refpath),
                        witness=_hash(study.output("live",i,"carry")),final_memory=digest_json(memory)))
    elapsed=process_time()-cpu
    donor=sum(r["native_reset_cpu_s"] for r in log)
    full=sum(r["native_target_cpu_s"] for r in log)
    summary=dict(n=n,points=sum(len(q["reused"]) for q in log),reused=sum(sum(q["reused"]) for q in log),
                 native_target_cpu_s=full,native_donor_cpu_s=donor,observed_candidate_cpu_s=elapsed,observed_wall_s=perf_counter()-wall,
                 candidate_speedup=full/elapsed,paired_speedup=(full+donor)/(elapsed+donor),
                 scope="Target time includes reading both archives, digesting all independent events, commands and learning updates, "
                       "and native fallback; native point CPU of the donor is charged once in the paired estimate.")
    _write(ROOT/f"verified-{n}.json",dict(protocol=protocol,summary=summary,rows=log))
    print(summary,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--core",type=int,default=1)
    cli.add_argument("--n",type=int,default=24)
    args=cli.parse_args()
    verify(args.core,args.n)
