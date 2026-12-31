"""CL1991. Audit the optical estimates, receipt stream, learned change and powered flights."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import gzip
import numpy as np

from . import drop_shadow_trial as study
from .drop_shadow_trial import field, ROOT, ROLES

OUT=ROOT/"summary.json"


def plain(d):
    return {k:tuple(v) if isinstance(v,list) else v for k,v in d.items()}


def packets(stream):
    events=[]
    visual=[field.field_vision.Estimate(**plain(v)) for v in stream["sight"]]
    for (o,w,r),v in zip(stream["events"],visual,strict=True):
        p=plain(o)
        p["frames"]=tuple(field.stream.Frame(**plain(f)) for f in p["frames"])
        if p["limits"] is not None:
            p["limits"]=tuple(map(tuple,p["limits"]))
        obs=field.stream.Observation(**p)
        d=plain(w)
        if d["cue"] is not None:
            d["cue"]=field.session.Cue(**d["cue"])
        req=field.session.Proposal(**d)
        receipt=field.stream.Receipt(**plain(r))
        assert obs.time==v.time and obs.valid and receipt.valid
        for f in obs.frames:
            assert f.stamp<=f.processed<=obs.time+1.e-10
            if f.wrist_stamp is not None:
                assert f.wrist_stamp<=f.wrist_processed<=obs.time+1.e-10
        if v.stamp is not None:
            assert v.stamp<=obs.time+1.e-10
        assert obs.time<=receipt.ack<obs.time+1./30
        events.append((obs,req,receipt))
    return events,visual


def trajectory(p,events,row):
    """Regenerate the measured joint readings, impacts and hold from applied references."""
    n=len(events)
    assert n==field.STEPS
    home=p[:5]
    emitted,active=[],[]
    ref=home
    for i,(obs,req,ack) in enumerate(events):
        assert np.array_equal(obs.home,home) and np.array_equal(obs.ref,ref)
        step=np.rint(np.array(req.change)/field.session.TICK)
        ref=ref+step*field.session.TICK
        assert (np.array_equal(ack.issued,ref) and ack.wrote==bool(step.any())
                and ack.retained!=ack.wrote)
        emitted.append(np.rint((ref-home)/field.session.TICK))
        active.append(req.enabled)
    assert emitted and np.array_equal(emitted,row["command"])
    u=np.array([emitted])
    world=field.c.Court(p)
    dense=world.advance(u,dense=True)
    extra=world.advance(np.repeat(u[:,-1:],15,axis=1))
    state=np.vstack([world.start[0],dense[0,:-1,-1]])
    assert np.array_equal(state[:,field.c.TIME],[o.time for o,_,_ in events])
    assert np.array_equal(home+np.rint(state[:,field.c.Q])*field.session.TICK,
                          [o.q for o,_,_ in events])
    check,=field.audit.measured(dense,u,np.array([active]),extra)
    check.update(command=row["command"],decision_ms=None)
    study.audit.measure(check,p,dense)
    assert all(row[k]==v for k,v in check.items())
    assert row["confirm"]==[i for i,(_,w,_) in enumerate(events) if w.confirm]


def audit(scene):
    flags,offers=study.room(scene["index"])
    assert scene["flags"]==flags and np.array_equal(scene["params"],offers)
    players={role:study.start(role) for role in ROLES}
    for j,(p,game) in enumerate(zip(offers,scene["rounds"],strict=True)):
        streams=game["streams"]
        assert set(game["players"])==set(players)
        assert set(streams)=={s["tag"] for s in game["players"].values()}
        playing={}
        for tag,stream in streams.items():
            pair=playing[tag]=packets(stream)
            trajectory(p,pair[0],stream["motion"])
        score={}
        for role,actor in players.items():
            r=game["players"][role]
            assert r["before"]==actor.save()
            assert np.array_equal(actor.weights(),r["weights"])
            assert r["tag"]==sha256(actor.weights().tobytes()).hexdigest()
            # Reissue from already available estimates, even across a process boundary.
            actor=players[role]=study.start(role)
            actor.restore(r["before"])
            reading=study.replay(actor,*playing[r["tag"]])
            assert r["reading"]==json.loads(json.dumps(reading,allow_nan=False))
            assert r["after"]==actor.save()
            stream=streams[r["tag"]]
            score[role]=dict(**stream["motion"],ms=stream["ms"],tag=r["tag"],
                             count=0 if r["after"]["reader"] is None else r["after"]["reader"]["count"])
        if not j:
            assert len({score[r]["tag"] for r in ROLES[:3]})==1
        yield dict(index=scene["index"],offer=j,flags=flags,score=score)


def panel(sequence):
    def describe(role):
        rows=[r["score"][role] for r in sequence]
        data=field.audit.summary(rows)
        data.update(late=sum(r["late"] for r in rows),registered=sum(r["registered"] for r in rows),
                    coast_mm=float(np.mean([r["coast_mm"] for r in rows])),
                    powered50=sum(r["strict"] for r in rows),
                    ms_median=np.median([r["ms"] for r in rows],axis=0).tolist(),
                    ms_max=max(r["ms"][-1] for r in rows),
                    scores=[r["power"] for r in rows],counts=[r["count"] for r in rows])
        return data

    def compare(b):
        other=[r["score"][b] for r in sequence]
        ours=[r["score"]["curve"] for r in sequence]

        def diff(stat):
            net={}
            for r,x,y in zip(sequence,ours,other,strict=True):
                i=r["index"]
                net[i]=net.get(i,0)+int(stat(x))-int(stat(y))
            return dict(total=sum(net.values()),trimmed=sum(net.values())-max(0,max(net.values())),
                        gained=sum(stat(x)>stat(y) for x,y in zip(ours,other)),
                        lost=sum(stat(x)<stat(y) for x,y in zip(ours,other)))
        return dict(power=diff(lambda r:r["power"]),
                    same=sum(x["tag"]==y["tag"] for x,y in zip(ours,other)),
                    **{key+str(n):diff(lambda r:r[key]>=n)
                       for key in ("power","strict") for n in (1,2,3)})

    return dict(data={k:describe(k) for k in ROLES},comparison={k:compare(k) for k in ROLES[1:]})


def run():
    t=process_time()
    cpu=0.
    inputs=study.pins()
    files={Path(__file__),*map(Path,inputs)}
    events=[]
    for i in range(12):
        path=ROOT/f"scene-{i}.json.gz"
        files.add(path)
        d=json.loads(gzip.decompress(path.read_bytes()))
        assert d["pins"]==inputs and d["index"]==i
        cpu+=d["cpu"]
        events.extend(audit(d))
    block={k:panel([r for r in events if r["offer"]==j])
           for j,k in enumerate(("first","second","third"))}
    later=[r for r in events if r["offer"]]
    block.update(all=panel(events),later=panel(later))
    for k,levels in (("matched",[.55,.695]),("direction",["ordinary","spin","tilt"]),
                     ("law",["constant","both"])):
        for level in levels:
            block[str(level)]=panel([r for r in later if r["flags"][k]==level])
    advanced=all(q["power"]["total"]>0 and q["power2"]["total"]>0
                 for k,q in block["later"]["comparison"].items() if k in ("broad","desk"))
    for name,row in block.items():
        print(name,[(s["powers"],*s["runs"][:3]) for s in row["data"].values()])
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    with OUT.open("x") as f:
        json.dump(dict(data=block,advance=advanced,cpu=cpu+process_time()-t,pins=pins),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
