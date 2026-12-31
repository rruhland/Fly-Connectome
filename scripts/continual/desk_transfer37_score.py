"""CL2037. Recompute actions from public histories, then grade coverage and transfer."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import desk_transfer37 as task, desk_transfer37_compare as swaps
from . import desk_transfer37_support as challenge
from .desk_transfer37 import live,motor,delivery,prior,judge,ROOT,ROLES,N,M

OUT=ROOT/"summary.json"
CLOCK=live.s.stream


class Recorded(motor.Session):
    def initial(self,obs):
        return self.start_angle


def replay(row,actor,offset):
    """Inputs are detections, held image fit and previous proposals and receipts."""
    learner=Recorded(actor.weights(),prior.STEERING(),actor.estimate().values(),offset)
    angle=live.active.angle
    a=row["tilt"]
    learner.start_angle=angle.MISSING if a is None else angle.Reading(a,angle.SIGMA,True)
    learner.vision=live.replay.Optics("paired")
    trace=motor.Trace()
    tape=[]
    for record in row["log"]:
        now,q,blade,marks,enabled,ended,reason,ref=record
        if not tape:
            home=np.asarray(ref)
        else:
            np.testing.assert_array_equal(ref,receipt.issued)
        frames=tuple(CLOCK.Frame(**f) for f in marks)
        for f in frames:
            assert f.stamp<=f.processed<=now
            if f.wrist is not None:
                assert f.wrist_stamp<=f.wrist_processed<=now
        obs=CLOCK.Observation(now,None,tuple(q),tuple(ref),tuple(home),None,blade,frames,
                              False,False,True)
        request,receipt=live.s.issue(learner,obs)
        assert (request.enabled,request.ended,request.reason)==(enabled,ended,reason)
        tape.append(np.rint((receipt.issued-home)/live.s.session.TICK).astype(int).tolist())
        trace.observe(obs,request,receipt)
    np.testing.assert_array_equal(tape,row["command"])
    evidence=trace.reading()
    signal=motor.evidence(trace.horizontal(),evidence)
    assert json.loads(json.dumps(signal))==row["signal"]
    assert json.loads(json.dumps(live.records.bank.pack(evidence)))==row["reading"]
    return evidence,signal


def check(data):
    output={}
    for k in ROLES:
        actor=live.prior.player("curve")
        drift=motor.Memory(motor.CANDIDATES["drift"])
        rows=[]
        for j,entry in enumerate(data["histories"][k]):
            row=data["rows"][entry["row"]]
            assert entry["before"]==actor.save() and drift.value==entry["pre"]
            offset=drift.adjustment(actor.estimate().values())
            assert offset.tolist()==entry["offset"]
            reading,signal=replay(row,actor,offset)
            if k!="frozen":
                actor.update(reading)
            if k=="drift":
                drift.update(signal)
            assert actor.save()==entry["after"] and drift.value==entry["post"]
            if j==0:
                assert entry["row"]==0
            assert row["combined"]==row["both"]<=row["power"]
            assert row["combined50"]==row["both50"]<=row["strict"]
            rows.append(row)
        assert len(rows)==M
        output[k]=rows
    return output


def counts(rows,key):
    y=np.array([a[key] for a in rows])
    return dict(total=int(y.sum()),first_to_four_and_eight=[int((y>=j).sum()) for j in (1,2,3,4,8)],
                median=float(np.median(y)),maximum=int(y.max()))


def movement(r,field):
    seq=r[field]
    return next((j/30. for j,m in enumerate(seq) if np.max(np.abs(m))>=.5),None)


def summarize(rows):
    valid=[r for r in rows if r["active"] and r["hits"]]
    early=lambda k:sum(movement(r,k) is not None and movement(r,k)<r["hits"][0][3] for r in valid)
    measured="observed_pitch" in rows[0]
    lead=[(r["hits"][0][3]-r["start"]/30.)*1000 for r in valid]
    return dict(n=len(rows),armed=sum(r["active"] for r in rows),
            measured_pre=early("observed_pitch") if measured else None,
            issued_pre=early("command"),late=sum(r["late"] for r in rows),
            activated_lead_ms=None if not lead else float(np.median(lead)),
            read=sum(bool(r["reading"]) for r in rows),drift=sum(bool(r["signal"]) for r in rows),
            initial=sum(r["first"] for r in rows),angles=sum(r["tilt"] is not None for r in rows),
            **{k:counts(rows,k) for k in ("power","strict","both","both50")},
            **{k:np.mean([r[k] for r in rows],axis=0).tolist() for k in
                  ("issued","measured","coast","held_axes")})


def compare(rows,base):
    y=np.array([r["both"] for r in rows])
    x=np.array([r["both"] for r in base])
    result={}
    for j in (1,2,3,4):
        delta=((y>=j).astype(int)-(x>=j)).reshape(N,M)
        result[str(j)]=dict(gained=np.argwhere(delta==1).tolist(),
                            lost=np.argwhere(delta==-1).tolist(),
                            trim=int(delta.sum()-max(0,delta.sum(1).max())))
    changes=[]
    for i,(a,b) in enumerate(zip(rows,base,strict=True)):
        step=judge.score.divergence(a,b)
        if step is not None:
            assert i%M and a["log"][step][:4]==b["log"][step][:4]
            first=step/30.
            changes.append([i//M,i%M,step,bool(len(b["hits"])>=2 and first<b["hits"][1][3])])
    return dict(levels=result,changes=changes)


def meets(drift,prior,frozen,contrasts):
    approve=all(v["levels"]["3"]["trim"]>0 and v["changes"] for v in contrasts.values())
    for prev in (prior,frozen):
        for k in ("both","both50"):
            for i in range(3):
                if k=="both50" and i<2:
                    continue
                approve=approve and drift[k]["first_to_four_and_eight"][i]>=prev[k]["first_to_four_and_eight"][i]
    return bool(approve and all(drift["measured"][i]<=1.05*prior["measured"][i] for i in (2,3)))


def support(data):
    out={}
    for case in challenge.CASES:
        out[case]={}
        for gate in challenge.review.GATES:
            taps=[v["results"][case]["first"][gate] for v in data["rows"]]
            out[case][gate]=sum(t is not None for t in taps)
    a=[v["results"] for v in data["rows"]]
    below={k:sum((t:=v["line"]["first"][k]) is not None and t<d["different"]
              for v,d in zip(a,data["rows"],strict=True)) for k in challenge.review.GATES}
    return dict(samples=out,before_difference=below,
                false={k:sum(out[c][k] for c in challenge.IMAGES.NEGATIVES)
                       for k in challenge.review.GATES})


def main():
    t=process_time()
    files=task.sources()|{Path(__file__)}
    cost=0.
    def read(path):
        nonlocal cost
        d=delivery.read(path)
        files.update({path,*map(Path,d["pins"])})
        cost+=d["cpu"]
        return d
    held=support(read(challenge.PATH))
    crossed={k:summarize([r for vs in v for r in vs]) for k,v in read(swaps.OUT)["results"].items()}
    outputs={}
    for mode in ("proxy","mjpg"):
        rooms=[check(read(task.path(i,mode))) for i in range(N)]
        rows={k:[r for hist in rooms for r in hist[k]] for k in ROLES}
        all_rows={k:summarize(v) for k,v in rows.items()}
        contrasts={k:compare(rows["drift"],rows[k]) for k in ("frozen","prior")}
        outputs[mode]=dict(motors=all_rows,contrasts=contrasts,by_room=[
            {k:summarize(v) for k,v in history.items()} for history in rooms],
            by_index=[summarize(rows["drift"][j::M]) for j in range(M)],
            grip={k:summarize([v for t,v in enumerate(rows["drift"]) if (t//M%M==t%M)==oblique])
                  for k,oblique in (("oblique",True),("ordinary",False))},
            confirms=meets(**all_rows,contrasts=contrasts))
        print(mode,all_rows["drift"]["both"],[len(x["changes"]) for x in contrasts.values()],flush=True)
    with OUT.open("x") as f:
        json.dump(dict(visible=outputs,held=held,crossed=crossed,cpu=cost+process_time()-t,
                       decisions=2*len(ROLES)*N*M*60,pins=delivery.pins(files)),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
