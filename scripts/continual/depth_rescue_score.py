"""CL1882. Reconstruct each movement, including the online and frozen branch."""
from pathlib import Path
import time
import numpy as np

from . import depth_rescue as study, rim_authority_setup as bench
from .depth_rescue import ROOT, ROLES, control, pair, old, films, sessions
from .entry_repeat_score import replay, compare

RESULT = ROOT/"results.json.gz"
PROBE = control.probe
STEP = 360./4096.


def inputs():
    return [*study.inputs(),Path(__file__),Path(bench.__file__),Path(PROBE.__file__),
            *(Path(m.__file__) for m in (old,old.films,old.audit,replay,replay.verifier,
                                         replay.verifier.quality,compare,bench.governor.verify))]


def issue(i,k,r,p,state,fit,play,sim,end):
    law = study.law(k)
    e = bench.prepare(i,r,p,state,law,fit)
    start,j = e["r"]["start"],e["switch"]
    delivered = bench.governor.verify.delivered(r)
    y = None
    if j is not None:
        a = delivered[start+j+16]["obs"]["shaft"]
        phase,period,_ = e["cycle"][0]
        y = PROBE.offset(a,(1.-phase)*period/30)
    sign = PROBE.direction(y)
    w = np.array(law["depth"])[None]
    x = control.skill.command(e,w,sign*law["polarity"])
    memory = state[None].copy()
    u,q = play(p,e,x,memory,learning="fixed" if law["freeze"] else "carry",detail=True)
    if law["freeze"]:
        np.testing.assert_array_equal(memory[0],state)
    pair.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0,:,:3],[t["measured"][1:4] for t in r["trace"][16:]],atol=1.e-8,rtol=0.)
    delta = x[0]-e["x"]
    for index,t in enumerate(e["frames"]):
        h = start+index
        body = q[0,h,3:6]
        np.testing.assert_allclose(t["rateReadout"]["body"],body,rtol=0,atol=1.e-9)
        np.testing.assert_array_equal(t["encoder"],q[0,h,6:9])
        if j is None or index<j:
            assert not t.get("depthChange")
            continue
        proof = t["depthChange"]
        assert proof["sign"]==sign
        if y is None:
            assert proof["projection"] is None
        else:
            assert abs(y-proof["projection"])<1.e-9
        ref = u[0,h-1,1:4]-e["origin"]
        v = u[0,h-1,1:4]-u[0,h-2,1:4]
        features = np.stack([np.ones(3),np.clip((body-.45)/.32,-1.5,1.5),ref/24.,v/8.],axis=1)
        np.testing.assert_allclose(proof["add"],(features*delta[index,2:].reshape(3,11)[:,:4]).sum(1),
                                   rtol=0,atol=1.e-9)
    hits = sim(p,u,e["setup"])[0]
    np.testing.assert_allclose(hits[hits[:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),
                               rtol=0.,atol=1.e-7)
    n,z = pair.common.grade(sim,e,u)
    assert old.check.count(r,45)==n[6,0] and old.check.count(r,50)==z[6,0]
    record = replay.verifier.record(r,dict(phases=n[:,0],high_phases=z[:,0]),end)
    active = sum(c["speed"]>.05 for c in r["contacts"][1:1+record["rises"]])
    record.update(shift=sign,projection=y,onset=start,switch=j,active=active)
    return record


def verify(i,constants,fit,files,play,sim):
    data,states,receipts = [],[],{}
    for k in ROLES:
        if not study.use(i,k):
            data.append(data[0])
            states.append(states[0])
            continue
        with study.config(i,k):
            r,proof,_,state = old.verify(i,study.fresh.mode(i),files)
        assert not proof["removed"] and r["seed"]==study.FIRST+i
        receipts[k] = proof
        data.append(r)
        states.append(state)
    for state in states[1:]:
        np.testing.assert_array_equal(state,states[0])
    first = {k:replay.first(data[0],r) for k,r in zip(ROLES,data,strict=True)}
    row = dict(i=i,seed=study.FIRST+i,first=first,receipts=receipts)
    if i>=24:
        assert all(j is None for j in first.values())
        for r in data:
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
        return row
    with study.config(i,"online"):
        p = old.mechanics(i,data[0],constants)
        end = min(map(replay.stop,data))
        for k,r in zip(ROLES,data,strict=True):
            row[k] = issue(i,k,r,p,states[0],fit,play,sim,end)
    for k in ("base","mirror"):
        assert row["online"]["shift"]==row[k]["shift"]
        assert first[k] is None or first[k]>=row[k]["switch"]+row[k]["onset"]+1
    return row


def stats(rows,k):
    ref = [dict(r,landing=r["online"]) for r in rows]
    info = compare.summary(ref,k)
    tail = [r[k]["motion"]["tail"] for r in rows if all(
            r[v]["motion"] and r[v]["motion"]["tail_frames"]==15 for v in ROLES)]
    info.update(tail=[len(tail),np.mean(tail) if tail else None],
                active=sum(r[k]["active"] for r in rows),entered=sum(r[k]["switch"] is not None for r in rows),
                triggered=sum(bool(r[k]["shift"]) for r in rows),
                different=sum(r["first"][k] is not None for r in rows),
                motion=replay.verifier.continuity([r[k] for r in rows],"motion"))
    return info


def main():
    files = inputs()
    rows = []
    constants,fit = old.archive.sim.constants(),bench.governor.screen.weights()
    with pair.runtime() as (play,sim):
        for i in range(28):
            # Generation can proceed concurrently. Wait only for the complete single-release records.
            for k in ROLES:
                if not study.use(i,k):
                    continue
                f = ROOT/k/f"cost-{study.fresh.mode(i)}-{i}.json"
                until = time.monotonic()+90
                while not f.exists() or not f.read_bytes().endswith(b"\n"):
                    if time.monotonic()>until:
                        raise FileNotFoundError(f)
                    time.sleep(.5)
            rows.append(verify(i,constants,fit,files,play,sim))
            print(i,pair.cpu(),flush=True)
    generation = sum(p["cpu"] for r in rows for p in r["receipts"].values())
    sessions.base.write(RESULT,dict(rows=rows[:24],holds=rows[24:],cpu=pair.cpu(),generation=generation,
                                    stats={k:stats(rows[:24],k) for k in ROLES},pins=films.src.pins(files)))


if __name__=="__main__":
    main()
