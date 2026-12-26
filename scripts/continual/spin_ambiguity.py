"""CL1439. Diagnostic intersection of admissible pitch edits on swapped spin."""
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import resource
from statistics import median

import numpy as np

from .spin_prefix import ROOT,HISTORIES

MENU = np.array(list(product([0,-8,8,-16,16],repeat=3)))
COMMON = np.ptp(MENU,axis=1)==0
ALL = np.ones(len(MENU),dtype=bool)
PATHS = {"cl1434":"cl1434_lively_surface","cl1420":"cl1420_as_placed"}


def edits(issued,origin,cut,stop,menu=MENU):
    """Apply a constant target offset ramp, anchored before the first edit."""
    u=np.asarray(issued)
    out=np.broadcast_to(u,(len(menu),*u.shape)).copy()
    assert 0<cut<stop<=len(u)
    low=np.maximum(-34,origin[1:4]-34)
    high=np.minimum(34,origin[1:4]+34)
    for j in range(cut,stop):
        k=4*(j-cut+1)
        target=np.clip(u[j,1:4]+np.clip(menu,-k,k),low,high)
        prev=out[:,j-1,1:4]
        out[:,j,1:4]=np.clip(target,prev-8,prev+8)
    out[:,stop:]=out[:,stop-1:stop]
    np.testing.assert_array_equal(out[0],u)
    assert np.max(np.abs(out))<=34 and np.max(np.abs(out-origin))<=34
    assert np.max(np.abs(np.diff(out,axis=1)))<=8
    return out


def revisions(trace):
    cuts={}
    for j,t in enumerate(trace):
        if t['stopped']:
            break
        if not t['started']:
            continue
        cuts.setdefault("start",j)
        e=t['effect']
        if t['choice'] and e['n'] in (1,2) and e['label'] is not None and e['request']:
            cuts.setdefault(f"revision{e['n']}",j)
    return cuts


def runs(h):
    return np.cumprod((h[:,1:,0]>.05)&(h[:,1:,1]>=.045),axis=1).sum(axis=1)


def agreement(a,b,threshold):
    good=(a>=threshold)&(b>=threshold)
    separate=bool((a>=threshold).any() and (b>=threshold).any())
    return dict(separate=separate,shared=bool(good.any()),original=bool(good[0]),
                conflict=separate and not good.any(),count=int(good.sum()))


def mm(z,i):
    return 1000*np.hypot(z[:,i,2],z[:,i,4])


def opportunity(h,z,i,mask):
    r=runs(h)[mask]
    retained=r>=i-1
    crosses=retained&(z[mask,i,3]>0)
    d=mm(z[mask],i)
    return dict(retained=int(retained.sum()),touch=bool((retained&(h[mask,i,3]>0)).any()),
                power=bool((r>=i).any()),best=int(r.max()),
                radius=float(d[crosses].min()) if crosses.any() else None)


def paired(h,z,b,w,mask):
    first,other=runs(h)[mask],runs(b)[mask]
    d,e=mm(z,1)[mask],mm(w,1)[mask]
    valid=(z[mask,1,3]>0)&(w[mask,1,3]>0)
    worst=np.maximum(d,e)
    # Break ties toward smallest offset norm, then deterministic menu order.
    idx=int(np.lexsort(((MENU[mask]**2).sum(axis=1),-other))[0])
    return dict(second=agreement(first,other,1),pair=agreement(first,other,2),
                ceiling=int(first.max()),opposite=int(other.max()),wrong=int(first[idx]),
                original=int(first[0]),opposite_original=int(other[0]),
                initial_mm=float(worst[0]) if valid[0] else None,
                best_mm=float(worst[valid].min()) if valid.any() else None)


def analyze(r,raw,test,where):
    p=np.array(r["params"])
    backwards,still=p.copy(),p.copy()
    backwards[-4]*=-1
    still[-4]=0
    cuts=revisions(raw["trace"][r["cut"]:])
    assert cuts["start"]==r["lock"]
    u=np.array(r["commands"][0])
    n=len(raw["contacts"])
    out=dict(seed=r["seed"],group=r["group"],offer=r["offer"],level=r["level"],
             spin=p[-4],cuts=cuts,opportunity={})
    for name,cut in cuts.items():
        v=edits(u,p[110:115],cut,r["length"])
        h,z=test(p,v),where(p,v)
        if name=="start":
            b,w=test(backwards,v),where(backwards,v)
            a,c=test(still,v[:1]),where(still,v[:1])
            for alt,alt_z in ((b,w),(a,c)):
                # All movement before impact and all first crossings coincide.
                np.testing.assert_array_equal(alt[:,0,[0,2,3,4]],h[:len(alt),0,[0,2,3,4]])
                np.testing.assert_array_equal(alt_z[:,0,2:],z[:len(alt),0,2:])
            np.testing.assert_allclose(h[0,:n],r["checks"][0],rtol=0,atol=1e-7)
            np.testing.assert_allclose(np.hypot(z[0,:n,2],z[0,:n,4]),h[0,:n,2],rtol=0,atol=1e-7)
            np.testing.assert_allclose(z[0,:n,:2],[x["outgoing"][:2] for x in raw["contacts"]],rtol=0,atol=1e-7)
            out["paired"]={k:paired(h,z,b,w,m) for k,m in (("all",ALL),("common",COMMON))}
            i=1+int(runs(h)[0])
            edge=n==i and z[0,i,3]>0
            out.update(runs=i-1,edge=bool(edge),end=raw["end"],contacts=n)
            if not edge:
                break
            x,t,y=z[0,i,2:]
            prev=z[0,i-1]
            out.update(x=1000*x,y=1000*y,radius=float(mm(z, i)[0]),time=t,
                       prior=prev[3],travel=1000*(t-prev[3])*prev[1],vy=prev[1],
                       previous_y=1000*prev[4])
            for label,g,geo in (("reverse",b,w),("still",a,c)):
                out[label]=dict(runs=int(runs(g[:1])[0]),touch=bool(g[0,i,3]),
                                y=float(geo[0,i,4]*1000) if geo[0,i,3] else None)
        out["opportunity"][name]=dict(
            before_prior=30*out["prior"]-p[107]-cut,
            before_miss=30*out["time"]-p[107]-cut,
            all=opportunity(h,z,i,ALL),common=opportunity(h,z,i,COMMON))
    return out


def summary(rows):
    edges=[r for r in rows if r["edge"]]
    out=dict(offers=len(rows),hits=sum(r["runs"] for r in rows),edge=len(edges),
             handle=sum(bool(abs(r["y"])>=abs(r["x"])) for r in edges),loss={},paired={})
    for run in sorted(set(r["runs"] for r in edges)):
        x=[r for r in edges if r["runs"]==run]
        cases={}
        for cut in ("start","revision1","revision2"):
            z=[r["opportunity"][cut] for r in x if cut in r["opportunity"]]
            if not z:
                continue
            cases[cut]=dict(n=len(z),before=sum(bool(j["before_prior"]>0) for j in z),
                            early=sum(bool(j["before_prior"]>=2) for j in z))
            for menu in ("common","all"):
                scores=[j[menu] for j in z]
                cases[cut][menu]=dict(touch=sum(j["touch"] for j in scores),
                        power=sum(j["power"] for j in scores),
                        radius=median(j["radius"] for j in scores))
        out["loss"][run+2]=dict(n=len(x),radius=median(r["radius"] for r in x),
             travel=median(abs(r["travel"]) for r in x),
             signs=sum(bool(r["spin"]*r["y"]<0) for r in x),cases=cases,
             controls={k:dict(touch=sum(r[k]["touch"] for r in x),power=sum(r[k]["runs"]>run for r in x),
                             retained=sum(r[k]["runs"]>=run for r in x)) for k in ("reverse","still")})
    for menu in ("all","common"):
        group=[r["paired"][menu] for r in rows]
        out["paired"][menu]=dict(
            tasks={k:{v:sum(int(j[k][v]) for j in group) for v in ("original","shared","separate","conflict")}
                   for k in ("second","pair")},
            radius={k:median(j[k] for j in group if j[k] is not None) for k in ("initial_mm","best_mm")},
            hits={k:sum(j[k] for j in group) for k in ("ceiling","opposite","wrong","opposite_original")},
            gains=sum(max(0,j["wrong"]-j["original"]) for j in group),
            losses=sum(max(0,j["original"]-j["wrong"]) for j in group))
    return out


def main():
    from . import edge_axis as edge, sliding_impact as fork
    files={Path(__file__),Path(__file__).with_name("spin_prefix.py"),ROOT/"PROTOCOL.md",
           Path(edge.__file__),Path(fork.__file__),fork.CONTACT,fork.sim.CPP,
           Path(fork.sim.__file__),fork.sim.FIT,fork.sim.CPP.with_suffix(".cjs")}
    rows,stats,audits={},{},{}
    with fork.runtime() as test,edge.crossings() as where:
        for history in HISTORIES:
            src=ROOT.parent/PATHS[history]
            path=ROOT/f"{history}.json"
            saved=json.loads(path.read_text())
            files.update((path,src/"results.json",src/"vision/local/audit.json"))
            pins=json.loads((src/"results.json").read_text())["pins"]
            traces={}
            for g in range(4):
                data=src/f"vision/local/part-{g}.json.gz"
                assert sha256(data.read_bytes()).hexdigest()==pins[str(data)]
                files.add(data)
                with gzip.open(data) as f:
                    traces.update({r["seed"]:r for r in json.load(f)[:8]})
            audits[history]=fork.verify(test,saved["rows"])
            rows[history]=[analyze(r,traces[r["seed"]],test,where) for r in saved["rows"]]
            stats[history]=summary(rows[history])
            print(history,stats[history],flush=True)
    result=dict(rows=rows,stats=stats,audit=audits,menu=MENU.tolist(),capture_cpu=saved["cpu"],
                cpu=resource.getrusage(resource.RUSAGE_SELF).ru_utime)
    result["pins"]={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                    for p in sorted(files)}
    result["cpu"]=sum(r.ru_utime+r.ru_stime for r in
                  map(resource.getrusage,(resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))
    print(result["cpu"])
    (ROOT/"results.json").write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
