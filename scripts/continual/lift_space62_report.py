"""CL2062. Reissue active decisions, verify redistribution at each read and grade."""
from collections import Counter
from time import process_time
import json
import sys

import numpy as np
from . import steer_flight56_report as previous,lift_space62_transfer as play
from .lift_space62_transfer import aim,bank,live,delivery,ROOT,ROLES,T,fit

SHARED = ("ordinary","lateral","current","learned")


class Instrument(aim.Frame):
    def rates(self,w,ref,rate,q,dq,gap,speed,goal,on):
        step = super().rates(w,ref,rate,q,dq,gap,speed,goal,on)
        assert len(step)==1 and on[0]
        self.decisions.append((ref[0],rate[0],self.uncorrected[0],step[0]))
        return step


class Witness(play.Actor):
    def session(self):
        player = super().session()
        player.frame = Instrument(self.steer,self.signal(),self.lift)
        self.exposures = player.frame.decisions = []
        return player


def reserve(observed,row):
    command = np.array(row["command"],int)[:,1:4]
    before = np.vstack((np.zeros((1,3)),command[:-1]))
    steps = command-before
    enabled = np.array([v[5] for v in row["log"]],bool)
    assert len(observed)==enabled.sum()
    assert not np.any(steps[~enabled])
    if not observed:
        return {}
    ref,rate,old,new = np.array(observed).transpose(1,0,2)
    assert np.array_equal(ref,before[enabled]) and np.array_equal(new,steps[enabled])
    assert np.array_equal(rate,np.vstack((np.zeros((1,3)),steps[:-1]))[enabled])
    low = aim.motor.bound(-100.,ref,rate)
    high = aim.motor.bound(100.,ref,rate)
    for value in (old,new):
        assert np.array_equal(np.rint(value),value)
        assert ((low<=value)&(value<=high)).all()
    assert np.array_equal(old.sum(1),new.sum(1))
    up = (old[:,2]<high[:,2]) & (old[:,:2]>low[:,:2]).any(1)
    down = (old[:,2]>low[:,2]) & (old[:,:2]<high[:,:2]).any(1)
    return dict(reads=len(ref),up=int(up.sum()),down=int(down.sum()),either=int((up|down).sum()),
           both=int((up&down).sum()),changed=int((old!=new).any(1).sum()),
           rate=int((abs(new)==8).any(1).sum()),acceleration=int((abs(new-rate)==4).any(1).sum()),
           edge=int((abs(new+ref)==34).any(1).sum()))


def check(data):
    weights = play.models()
    seen = set()
    rows = data["rows"]
    hist = data["histories"]
    costs = {}
    for k in ROLES:
        stages = dict(first=Counter(),later=Counter())
        for i,attempts in enumerate(hist[k]):
            actor = Witness(k,weights)
            assert len(attempts)==T
            for j,item in enumerate(attempts):
                row = rows[item["row"]]
                seen.add(item["row"])
                assert (row["i"],row["j"])==(i,j)
                assert item["before"]==actor.save() and item["signal"]==actor.signal()
                if not j and k in ROLES[3:]:
                    assert item["row"]==hist["learned"][i][0]["row"]
                reading = previous.reissue(row,actor)
                costs_here = reserve(actor.exposures,row)
                stages["first" if j==0 else "later"].update(costs_here)
                actor.update(reading,row["record"])
                assert actor.save()==item["after"]
        costs[k] = stages
    assert len(seen)==len(rows)
    assert all(not costs[k]["later"]["changed"] for k in ("ordinary","lateral"))
    return len(ROLES)*len(hist["learned"])*T*live.s.STEPS,costs


def common(subset):
    records = {}
    for index in (1,2):
        impact = []
        for same in zip(*(subset[k] for k in SHARED),strict=True):
            if all(len(r["clearance"])>index for r in same):
                impact.append([[r["hits"][index][0],r["hits"][index][2],r["clearance"][index][1]]
                               for r in same])
        means = (np.mean(impact,axis=0)*1000.).tolist() if impact else [None]*len(SHARED)
        records[index+1] = dict(shared=len(impact),offers=len(subset["learned"]),means=dict(zip(SHARED,means)))
    return records


def twins(rows):
    index = np.array([[q["i"],q["j"]] for q in rows]).reshape(16,2,-1,2)
    assert (index[:,0,:,1]==index[:,1,:,1]).all()
    assert (index[:,0,:,0]+1==index[:,1,:,0]).all()
    def matched(key):
        values = np.array([r[key] for r in rows]).reshape(16,2,-1)
        def counts(x):
            return [int((x>=n).sum()) for n in (1,2,3,4)]
        return dict(offered=values.shape[0]*values.shape[-1],
                    one=counts(values[:,0]),other=counts(values[:,1]),
                    both=counts(values.min(1)),either=counts(values.max(1)),
                    modes_differ=[int(((values[:,0]>=n) != (values[:,1]>=n)).sum()) for n in (1,2,3,4)])
    return {key:matched(key) for key in ("combined","combined50")}



def propagation(subset,first):
    windows = {k:[] for k in ("change","plus_one","plus_three","second","third")}
    n = len(subset["learned"])
    for a,b in zip(subset["learned"],subset["lateral"],strict=True):
        assert (a["i"],a["j"],a["start"])==(b["i"],b["j"],b["start"])
        delta = np.array(a["command"])[:,1:4]-np.array(b["command"])[:,1:4]
        measured = np.rint(a["observed_pitch"])-np.rint(b["observed_pitch"])
        def add(k,j):
            if max(a["start"],b["start"])<=j<min(a["end"],b["end"]):
                windows[k].append([abs(delta[j].sum()),abs(measured[j].sum())])
        diff = np.flatnonzero((delta!=0).any(1))
        if len(diff):
            j = diff[0]
            if first:
                assert delta[j].sum()==0 and (measured[j]==0).all()
            for label,d in (("change",0),("plus_one",1),("plus_three",3)):
                add(label,j+d)
        for k,label in ((1,"second"),(2,"third")):
            if min(len(a["clearance"]),len(b["clearance"]))>k:
                j = int(np.ceil(30.*min(a["hits"][k][3],b["hits"][k][3])))-1
                add(label,j)
    def summary(v):
        return dict(n=len(v),different=np.count_nonzero(v,axis=0).tolist(),
                    mean=np.mean(v,axis=0).tolist()) if v else dict(n=0,different=[0,0],mean=None)
    return dict(offers=n,**{k:summary(v) for k,v in windows.items()})


def inspect(body):
    start = process_time()
    data = delivery.read(play.path(body))
    assert data["body"]==body
    verified,reserves = check(data)
    histories = {k:previous.earlier.cases(data,k) for k in ROLES}
    stages,changes,pairs,contacts = {},{},{},{}
    drift = {}
    for name,visits in dict(all=range(T),first=(0,),second=(1,),later=range(1,T),last=range(4,T)).items():
        rows = {k:[r for r in v if r["j"] in visits] for k,v in histories.items()}
        stages[name] = {k:previous.grade(v) for k,v in rows.items()}
        if name in ("first","later"):
            drift[name] = propagation(rows,name=="first")
        if name in ("all","later"):
            contacts[name] = common(rows)
            if body=="fresh":
                pairs[name] = {k:twins(v) for k,v in rows.items()}
            changes[name] = {k:previous.compare(rows["learned"],v,body=="fresh")
                             for k,v in rows.items() if k!="learned"}
    d = stages["later"]
    for key,a in d.items():
        print(body,key,a["n"],a["combined"],a["combined50"],a["positive"],a["negative"],flush=True)
    checks = {}
    for key,x in changes["later"].items():
        a,b = d["learned"],d[key]
        checks[key] = dict(robust=x["combined"]["omitted"]>0,openings=a["combined"][1]>=b["combined"][1],
                   triples=a["combined"][3]>=b["combined"][3],strict=a["combined50"][2]>=b["combined50"][2],
                   turns=a["measured"][3]<=1.05*b["measured"][3],jerk=a["measured"][2]<=1.05*b["measured"][2],
                   coast=a["coast"]<=1.05*b["coast"])
    with (ROOT/f"report-{body}.json").open("x") as f:
        json.dump(dict(body=body,stages=stages,comparison=changes,verified=verified,distinct=len(data["rows"]),
                   contacts=contacts,pairs=pairs,propagation=drift,reserves=reserves,checks=checks,active_cpu=data["cpu"],
                   audit_cpu=process_time()-start),f,indent=2,allow_nan=False)
        f.write("\n")


def training():
    stats = {}
    cost = 0.
    for name in ("pilot","practice","screen"):
        data = play.setups.load(name)
        z = data.context[::play.setups.COUNT,1].reshape(-1,2)
        for _,p in play.setups.paths(name):
            with np.load(p) as saved:
                cost += float(saved["cpu"])
        stats[name] = dict(initial=z.size,usable=int((z!=0).sum()),
            same_sign=int((z.prod(axis=1)>0.).sum()),later=len(data.start),armed=int((data.start<bank.TICKS).sum()))
    for p in (ROOT/"pilot.npz",ROOT/"screen.npz",*(fit.weights(k) for k in fit.ROLES)):
        with np.load(p,allow_pickle=False) as f:
            cost += float(f["cpu"])
    with np.load(ROOT/"screen.npz",allow_pickle=False) as f:
        stats["screen"]["comparisons"] = {k:dict(series=[int((f[k][:,1]>=j).sum()) for j in (1,2,3,4)],
             strict=[int((f[k][:,2]>=j).sum()) for j in (1,2,3,4)]) for k in f.files if k!="cpu"}
    return dict(stats,cpu=cost,rollouts_per_role=(fit.SIZE+2)*fit.BATCH*fit.GEN)


def combine():
    panels = {k:json.loads((ROOT/f"report-{k}.json").read_text()) for k in play.PRIMARY}
    if any(d["stages"]["later"]["learned"]["combined"][2]>=d["stages"]["later"]["ordinary"]["combined"][2]
           for d in panels.values()):
        panels.update({k:json.loads((ROOT/f"report-{k}.json").read_text()) for k in play.SHIFT})
    stats = training()
    cpu = stats["cpu"]+sum(v["active_cpu"]+v["audit_cpu"] for v in panels.values())
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(study="CL2062",training=stats,panels=panels,cpu=cpu),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    for k in sys.argv[1:]:
        if k=="summary":
            combine()
        elif play.path(k).exists():
            inspect(k)
