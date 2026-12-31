"""CL2046. Reissue each history, check common inputs and report measured outcomes."""
from dataclasses import replace
from hashlib import sha256
from statistics import median
from time import process_time
import json

import numpy as np

from . import pitch_field_report as base, sight_play46 as study
from .sight_play46 import ROOT,N,M,ROLES,live,learner,scene,archive,setup

CLOCK = live.s.stream
STEPS = live.s.STEPS


class Replay:
    """Consume successive saved optical descriptors and recompute the two cues."""
    def __init__(self,mode,records):
        self.mode = mode
        self.events = iter(records)
        self.strict = scene.public.legacy.Observer()
        self.trace = learner.Evidence(learner.Readout(study.readout()))

    def observe(self,obs):
        old = self.strict.read(obs.time,obs.blade,obs.frames)
        record = next(self.events)
        e = record["evidence"]
        assert old.paired==e["paired"]
        if e["pair"] is not None:
            assert (old.strict.projected is not None)==e["pair"]["available"]
            assert obs.frames and obs.frames[-1].stamp==e["point"][0]==old.strict.stamp
        result = self.trace.update(e)
        assert result["score"]==record["score"] and result["learned"]==record["learned"]
        return replace(old.strict,engage=old.paired if self.mode=="paired" else result["learned"])


def reissue(row,actor,mode):
    assert mode==row["mode"]
    agent = study.session(actor,Replay(mode,row["vision"]))
    log = row["log"]
    assert len(log)==len(row["vision"])==len(row["command"])==STEPS
    home = np.asarray(log[0][7])
    observed = np.array([r[1] for r in log])
    measured = np.asarray(row["observed_pitch"])[:STEPS]
    np.testing.assert_array_equal(observed[:,1:4],home[1:4]+np.rint(measured)*live.s.session.TICK)
    assert (observed[:,[0,4]]==home[[0,4]]).all()
    trace = live.guard.Trace()
    records = []
    active = []
    for j,(t,q,blade,frames,on,stop,reason,ref) in enumerate(log):
        if j:
            np.testing.assert_array_equal(ref,ack.issued)
        np.testing.assert_allclose(t,j/30.,atol=1.e-12,rtol=0.)
        packet = tuple(CLOCK.Frame(**f) for f in frames)
        for f in packet:
            assert f.stamp<=f.processed<=t
            if f.wrist is not None:
                assert f.wrist_stamp<=f.wrist_processed<=t
        obs = CLOCK.Observation(t,None,tuple(q),tuple(ref),tuple(home),None,blade,packet,False,False,True)
        request,ack = live.s.issue(agent,obs)
        assert (request.enabled,request.ended,request.reason)==(on,stop,reason)
        records.append(np.rint((ack.issued-home)/live.s.session.TICK))
        if on:
            active.append(j)
        trace.observe(obs,request,ack)
    assert not agent.orientation.present
    assert next(agent.vision.events,None) is None
    np.testing.assert_array_equal(records,row["command"])
    assert active==list(range(row["start"],row["end"]))
    end = min(STEPS,row["start"]+1)
    for k in range(end):
        assert log[k][1]==log[k][7]==log[0][7]
    reading = live.records.bank.pack(trace.reading())
    assert json.loads(json.dumps(reading))==row["reading"]
    live.replay.verify(row)
    for key,z in (("combined",.045),("combined50",.050)):
        heights = row["clearance"]
        assert row[key]==base.score.streak(row["hits"][:len(heights)],heights,z)


def branch(a,b):
    """The first different reference must be based on common public inputs."""
    def first(items):
        return next((i for i,(x,y) in enumerate(items) if x!=y),None)
    d = base.score.divergence(a,b)
    stop = STEPS if d is None else d+1
    for i in range(stop):
        x,y = a["log"][i],b["log"][i]
        assert x[:4]==y[:4] and x[7]==y[7]
        assert a["vision"][i]==b["vision"][i]
    rounded = first((x[1],y[1]) for x,y in zip(a["log"],b["log"],strict=True))
    image = first((x["hashes"],y["hashes"]) for x,y in zip(a["vision"],b["vision"],strict=True))
    assert rounded is None or rounded>=stop
    assert image is None or image>=stop
    return dict(at=d,checked=stop,rounded=rounded,image=image)


def load(i):
    data = archive.load(ROOT/f"room-{i}.json.gz")
    assert data["i"]==i and data["inputs"]==sha256(study.LOCK.read_bytes()).hexdigest()
    prior = archive.load(setup.path(i,"mjpg"))
    original = archive.load(study.optics.ROOT/f"original-{i}.json.gz")
    rows = {k:[] for k in ROLES}
    for key in ROLES:
        actor = live.prior.player("curve")
        assert len(data["histories"][key])==M
        for j,h in enumerate(data["histories"][key]):
            row = data["rows"][h["row"]]
            assert h["before"]==actor.save()
            reissue(row,actor,"paired" if key=="paired" else "learned")
            if key!="frozen":
                actor = live.prior.advance(actor,{"reading":row["reading"]})
            assert h["after"]==actor.save()
            archived = prior["rows"][prior["histories"]["prior"][j]["row"]]
            if key=="paired":
                assert archived["start"]==row["start"]
            stop = min(archived["start"]+1,row["start"]+1,STEPS)
            for r,v in zip(archived["log"][:stop],row["log"][:stop],strict=True):
                assert r[:4]==v[:4] and r[7]==v[7]
            if j==0:
                old = original["trials"]["oblique" if i%M==0 else "drop"]["rows"]
                for s,t in zip(old[:row["start"]+1],row["vision"]):
                    assert s["hashes"]==t["hashes"] and s["evidence"]==t["evidence"]
            rows[key].append(dict(row,**h,i=i,j=j))
    events = {k:[branch(a,b) for a,b in zip(rows["learned"],rows[k],strict=True)]
              for k in ("paired","frozen")}
    assert events["frozen"][0]["at"] is None
    return rows,events,len(data["rows"]),data["cpu"]


def threshold(record,key):
    return next((i for i,q in enumerate(record[key]) if max(map(abs,q))>=.5),None)


def med(values):
    return median(values) if values else None


def summarize(rows):
    if not rows:
        return dict(n=0)
    stats = base.grade(rows,True)
    valid = [r for r in rows if r["active"] and r["hits"]]
    second = [r for r in valid if len(r["clearance"])>1]
    lead = {}
    for key in ("start","command","observed_pitch"):
        margins = []
        for r in valid:
            j = r["start"] if key=="start" else threshold(r,key)
            if j is not None:
                margins.append((r["hits"][0][3]-j/30.)*1000.)
        lead[key] = dict(total=len(margins),strictly_before=sum(t>0. for t in margins),median_ms=med(margins))
    flag = {}
    for j,r in enumerate(rows):
        for step,event in enumerate(r["vision"][:r["start"]+1]):
            seen = event["evidence"]["paired"] if r["mode"]=="paired" else event["learned"]
            if seen:
                flag[j] = step
                break
        assert not r["active"] or j in flag
    lead["cue"] = dict(total=len(flag),coincident=sum(t==rows[j]["start"] for j,t in flag.items()),
                       strictly_before=sum(bool(rows[j]["hits"]) and t/30.<rows[j]["hits"][0][3]
                                           for j,t in flag.items()))
    stats["timing"] = lead
    stats["second"] = dict(n=len(second),lift_mm_s=base.average([1000*r["hits"][1][0] for r in second]),
                           height_mm=base.average([1000*r["clearance"][1][1] for r in second]))
    return stats


def contrast(a,b,events):
    matched = []
    common = []
    for x,y in zip(a,b,strict=True):
        assert (x["i"],x["j"])==(y["i"],y["j"])
        if "early" in x and "early" in y and y["early"][0]>0. and abs(x["early"][0]/y["early"][0]-1.)<=.1:
            matched.append([x["early"],y["early"]])
        if len(x["clearance"])>=2 and len(y["clearance"])>=2:
            common.append([[r["hits"][1][0]*1000.,r["hits"][1][3]*1000.,
                            r["clearance"][1][1]*1000.] for r in (x,y)])
    delta = {}
    for metric in base.METRICS:
        x,y = (np.array([r[metric] for r in rows]) for rows in (a,b))
        pairs = (x>=2).astype(int)-(y>=2).astype(int)
        groups = [int(pairs[i*M:(i+1)*M].sum()) for i in range(N)]
        delta[metric] = dict(total=int(x.sum()-y.sum()),net=sum(groups),omit=sum(groups)-max(0,max(groups)),
            gains=[int(((x>=k)&(y<k)).sum()) for k in base.REACH],
            losses=[int(((y>=k)&(x<k)).sum()) for k in base.REACH],rooms=groups)
    def earlier(t,n):
        return sum(r[t] is not None and len(y["hits"])>=n and r[t]/30.<y["hits"][n-1][3]
                   for r,y in zip(events,b,strict=True))
    delta["timing"] = dict(checked=sum(r["checked"] for r in events),
        changed=sum(r["at"] is not None for r in events),rounded=sum(r["rounded"] is not None for r in events),
        divergent_image=sum(r["image"] is not None for r in events),
        request_before_first=earlier("at",1),request_before_second=earlier("at",2),
        rounded_before_first=earlier("rounded",1),rounded_before_second=earlier("rounded",2))
    delta["common_second"] = dict(n=len(common),mean=base.average(common))
    delta["similar_speed"] = dict(n=len(matched),mean=base.average(matched))
    return delta


def run():
    start = process_time()
    assert study.LOCK.read_text()==study.inputs()
    groups = [load(i) for i in range(N)]
    roles = {k:[r for g in groups for r in g[0][k]] for k in ROLES}
    A,B = roles["learned"],roles["paired"]
    masks = dict(all=lambda a,b:True,first=lambda a,b:a["j"]==0,later=lambda a,b:a["j"]>0,
        oblique=lambda a,b:a["j"]==a["i"]%M,moved=lambda a,b:a["j"]==2,restored=lambda a,b:a["j"]>2,
        common=lambda a,b:a["active"] and b["active"],
        earlier=lambda a,b:a["start"]<b["start"] and b["active"],
        earlier_same_memory=lambda a,b:(a["start"]<b["start"] and b["active"] and a["before"]==b["before"]),
        equal_memory=lambda a,b:a["before"]==b["before"],
        changed_memory=lambda a,b:a["before"]!=b["before"],
        same=lambda a,b:a["start"]==b["start"] and a["active"],
        delayed=lambda a,b:a["start"]>b["start"] and a["active"],
        missed=lambda a,b:b["active"] and not a["active"],
        rescued=lambda a,b:a["active"] and not b["active"],
        neither=lambda a,b:not a["active"] and not b["active"])
    masks.update({f"visit{j+1}":(lambda a,b,i=j:a["j"]==i) for j in range(M)})
    masks.update({k:(lambda a,b,i=i:a["i"]//4==i) for i,k in enumerate(("nominal","early_arm","late_arm"))})
    masks.update({k:(lambda a,b,i=i:a["i"]%4==i) for i,k in enumerate(("weak","lively","nonlinear","dissipative"))})
    phases = {}
    for name,fn in masks.items():
        indices = [j for j,pair in enumerate(zip(A,B,strict=True)) if fn(*pair)]
        phases[name] = {k:summarize([r[j] for j in indices]) for k,r in roles.items()}
    events = {k:[dict(v,i=i,j=j) for i,g in enumerate(groups) for j,v in enumerate(g[1][k])]
              for k in ("paired","frozen")}
    changes = {k:contrast(A,roles[k],events[k]) for k in events}
    decision = {}
    for k,shift in changes.items():
        x,y = phases["all"]["learned"],phases["all"][k]
        decision[k] = dict(robust=shift["combined"]["omit"]>0,
            openings=x["combined"][1]>=y["combined"][1],triples=x["combined"][3]>=y["combined"][3],
            strict=x["combined50"][2]>=y["combined50"][2],coast=x["coast"]<=1.05*y["coast"],
            turns=x["measured"][3]<=1.05*y["measured"][3],jerk=x["measured"][2]<=1.05*y["measured"][2])
    totals = dict(study="CL2046",phases=phases,changes=changes,events=events,decision=decision,
                  distinct=sum(g[2] for g in groups),reissued=len(ROLES)*N*M*STEPS,
                  simulation_cpu=sum(g[3] for g in groups),report_cpu=process_time()-start)
    with (ROOT/"summary.json").open("x") as stream:
        json.dump(totals,stream,indent=2,allow_nan=False,default=lambda a:a.tolist())
        stream.write("\n")


if __name__=="__main__":
    run()
