"""CL1556. Frozen CL1552 readout on the remaining development cuts."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import crossing_edit_native as pilot
from .crossing_edit_native import edit, baseline, archive, split, local_drive

ROOT = Path('artifacts/cl1556_crossing_transfer')
LOCK = '2e84b7cde7d6b3eef923401c1ac9114616597d1d91bf612a369197b174d200c0'


def from_prefix(cuts,train,key,length,gain,packets):
    """Prior gain, cue key and only five public packets, no reads from the approach."""
    assert len(packets)==cuts.revise.K+1
    rates = cuts.worker.base.motor.recall(*train,key,'small')
    if length<=4:
        delta,weight = cuts.revise.change(packets[0],packets[-1])
        rates = cuts.revise.revise(train,key,rates,delta,weight*gain)
    return rates


def check(row,info):
    u = np.array(row['rates'])
    n = min(row['steps'])
    for j in (1,2):
        changes = np.flatnonzero(np.any(u[j,:n]!=u[0,:n],axis=1))
        if len(changes):
            assert changes[0]>=info['decision']>4
            info['first'] = int(changes[0])
    return info


def trial(t,fork,env,cut,settings,f,tape,dz,active):
    if active:
        actors = [edit.Actor(settings,f,tape,s) for s in (0.,1.,-1.)]
        source = t.A.shifted(env[2],cut,dz) if dz else cut
        out,u,q,steps = fork.evaluate(*env,source,actors)
        a = actors[0]
        k = a.start
        n = min(steps)
        assert n>k and np.all(q[:,:k+1]==q[:1,:k+1])
        for actor,command,valid in zip(actors,u,steps,strict=True):
            np.testing.assert_array_equal(a.edit,actor.edit)
            expected = tape.copy()
            expected[k:a.stop] += actor.sign*a.edit
            np.testing.assert_array_equal(command[:valid],np.clip(expected[:valid],-.8,.8))
        # Native termination can precede the forecast. Never fill in missing encoders.
        delivered = None
        if n-1-k>a.cut['index']:
            delivered = edit.describe(q[:,k:min(n,a.stop+1)],f,*settings[1:3],a.cut['index'])
        ref = edit.model.prior.references(a.ref,u[:,k:n],settings[-1])
        record = dict(dz=dz,steps=steps,legal=out['legal'].astype(bool).tolist(),
                      hit=(out['approach'][:,18]==1).tolist(),cut=a.cut,predicted=a.predicted,
                      delivered=delivered,ref_drift=(ref[:,-1]-ref[0,-1]).tolist(),
                      rates=u.tolist(),q=q.tolist())
        return record,out
    actor = edit.Actor(settings,f,tape,0)
    source = t.A.shifted(env[2],cut,dz) if dz else cut
    out,u,q,steps = fork.evaluate(*env,source,[actor])
    assert actor.predicted is None
    n = steps[0]
    np.testing.assert_array_equal(u[0,:n],tape[:n])
    record = dict(dz=dz,steps=steps,legal=[bool(out['legal'][0])]*3,
                  hit=[bool(out['approach'][0,18]==1)]*3,cut=actor.cut,
                  predicted=None,delivered=None)
    return record,out


def run():
    start = baseline.cpu()
    sys.setrecursionlimit(6500)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    from . import braking_credit as job
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==LOCK
    capture = edit.ROOT/'trials.json.gz'
    original = archive.read(capture)
    assert all(archive.digest(k)==v for k,v in original['pins'].items())
    second = {r['game']:r for r in original['rows']}
    practice,_,limits,pose,shift,manifest,sources = split.reverse_split()
    response,_,count = local_drive.acquire(practice,limits)
    settings = response,pose,shift,limits
    files = {Path(__file__),capture,protocol,*sources,*map(Path,original['pins'])}
    train = job.worker.training(files)
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    np.testing.assert_array_equal(limits,hand.limits[:,:5])
    rows,proofs = [],[]
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for slot in range(4):
                for s,p,tick,j,r,h in job.test.cases(slot,files):
                    if slot<2 and j==0:
                        continue
                    assert not s['received'] and not s['latch']
                    game = int(s['index'][0])
                    key = np.r_[r['choice']['f'],r['choice']['key']]
                    k = edit.model.start(key)
                    assert k>4
                    rev = r['revision']
                    packets = [v[1] for v in p['obs'][tick:tick+5]]
                    tape = from_prefix(job.cuts,train,key,rev['length'],rev['gain'],packets)
                    np.testing.assert_array_equal(tape,job.cuts.command(train,p,tick,r))
                    prefix = np.array([v[2] for v in p['obs'][tick+k-1:tick+k+1]])
                    ref = np.array(p['obs'][tick+k][3])
                    rates = tape[k:k+edit.model.LEAD+edit.model.WIDTH]
                    assert len(rates)==16
                    delta,cut,plan = edit.plan(settings,key,prefix,ref,rates)
                    recovery = r.get('recovery')
                    info = dict(slot=slot,game=game,id=p['card']['id'],leg=j,decision=k,
                                recovery=None if recovery is None else recovery-tick,
                                key=key.tolist(),changed=rev['changed'],active=plan is not None,
                                prefix=prefix.tolist(),ref=ref.tolist(),rates=rates.tolist())
                    if slot<2 and j==1:
                        archived = second[game]['trials'][0]
                        assert info['active']==(archived['predicted'] is not None)
                        for sign,u in zip((0,1,-1),archived['rates'],strict=True):
                            np.testing.assert_allclose(np.asarray(u)[k:k+9],
                                np.clip(rates[:9]+sign*delta[:9],-.8,.8),atol=1.e-10,rtol=0.)
                        proofs.append(check(archived,info))
                        continue
                    args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                    source = long.P.cache._Cut(s['state'],False,args)
                    trials = []
                    for i,dz in enumerate((0.,-.001,.001)):
                        rec,out = trial(t,job.fork,(long,sim,arena),source,settings,key[:6],
                                        tape,dz,info['active'])
                        assert info['active']==(rec['predicted'] is not None)
                        if not i:
                            side = job.engine.half_table.outcome(out['legal'],out['landing'])
                            job.engine.check(p,j,dict(side=int(side[0]),hit=rec['hit'][0]))
                            if info['active']:
                                check(rec,info)
                        trials.append(rec)
                    rows.append(dict(**info,trials=trials))
                    if info['active']:
                        print(info['id'],j,rec['legal'],flush=True)
                print(slot,len(rows),round(baseline.cpu()-start,2),flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows)==140 and len(proofs)==24
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(rows=rows,pilot=proofs,pins=pins,cpu=baseline.cpu()-start,
                  training=manifest['practice'],intervals=count)
    raw = json.dumps(result,separators=(',',':'),allow_nan=False).encode()
    with (ROOT/'trials.json.gz').open('xb') as f:
        f.write(gzip.compress(raw,mtime=0))


if __name__=='__main__':
    run()
