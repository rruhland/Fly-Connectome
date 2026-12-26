"""CL1634. Native branch grading and independent command replay, outside the teacher."""
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import late_meeting as model, late_meeting_capture as capture
from .late_meeting_capture import ROOT, cpu, history, digest, pins

HEIGHTS = (0.,-.001,.001)


def cuts(hand, long, data, i):
    args = (np.zeros_like(hand.actor.gain),data['q'][i],data['prev'][i],
            data['ref'][i],hand.limits[0])
    return long.P.cache._Cut(data['state'][i],False,args)


def grade(env, job, t, cut, batch):
    long,sim,arena = env
    assert np.max(abs(batch))<=.8 and batch.shape[1:]==(model.HORIZON,5)
    assert (batch[:,:4]==batch[:1,:4]).all()
    wins,hits = [],[]
    for dz in HEIGHTS:
        state = t.A.shifted(arena,cut,dz) if dz else cut
        with patch.object(job.fork,'H',model.HORIZON):
            out,u,q,n = job.fork.evaluate(long,sim,arena,state,
                [lambda j,q,ref,tape=tape:tape[j] for tape in batch])
        assert min(n)>4 and (q[:,:5]==q[:1,:5]).all()
        for actual,planned,count in zip(u,batch,n,strict=True):
            np.testing.assert_array_equal(actual[:count],planned[:count])
        wins.append(out['legal'].astype(bool).tolist())
        hits.append((out['approach'][:,18]==1).tolist())
        if not dz:
            result = dict(steps=n,q=[x[:m].tolist() for x,m in zip(q,n,strict=True)],
                          rates=batch.tolist())
    return dict(result,wins=wins,hits=hits)


def evaluate(env,job,t,cut,row,limits,bank,arm,shift):
    request = row['requests'][1]
    assert request['revision']['length']>4 and not request['revision']['changed']
    tick = request['tick']
    f = np.asarray(request['choice']['f'])
    ref = np.asarray(row['obs'][tick][3])
    start = cpu()
    original,radius,old = model.prior(bank,f,ref,limits,arm,shift)
    prefix = old[:model.PREFIX]
    codes,scores,radii = model.fit(f,ref,limits,arm,shift,prefix,original)
    proposed = model.decode(codes,60*f[2],prefix,ref,limits)
    best = int(np.argmin(scores))+1
    fit_cpu = cpu()-start
    n = min(46,len(row['actions'])-tick,request.get('recovery',tick+46)-tick)
    np.testing.assert_array_equal(old[:n],np.asarray(row['actions'][tick:tick+n])[:,:5])
    result = grade(env,job,t,cut,np.concatenate((old[None],proposed)))
    prior = history.scoring.detail(row)
    assert prior['hit']==result['hits'][0][0] and prior['legal']==result['wins'][0][0]
    m = min(n,result['steps'][0])
    np.testing.assert_allclose(result['q'][0][:m],[o[2] for o in row['obs'][tick:tick+m]],
                               rtol=0.,atol=1.e-10)
    return dict(result,id=row['card']['id'],panel=row['panel'],offset=row['shift'],tick=tick,
                f=f.tolist(),ref=ref.tolist(),prior_code=original.tolist(),radius=radius,
                codes=codes.tolist(),scores=scores.tolist(),predicted_radius=radii.tolist(),
                best=best,selected=best if radius>model.THRESHOLD else 0,
                checked_ticks=m,fit_cpu=fit_cpu)


def donor(rows, recipient):
    def distance(row):
        return np.linalg.norm(np.subtract(row['f'],recipient['f'])/model.motor.SCALE)
    options = []
    for row in rows:
        if row['id']==recipient['id'] or row['hits'][0][0]:
            continue
        stable = np.flatnonzero(np.all(row['wins'],axis=0)[1:])
        if len(stable):
            k = min(stable,key=row['scores'].__getitem__)
            delta = np.subtract(row['codes'][k],row['prior_code'])
            options.append((distance(row),row['id'],int(k)+1,delta))
    return min(options,key=lambda a:a[0]) if options else None


def transfer(env,job,t,cut,rows,row,limits):
    match = donor(rows,row)
    if not row['selected'] or match is None:
        return None
    dist,source,choice,delta = match
    old = np.asarray(row['rates'][0])
    codes = row['prior_code']+np.stack((delta,-delta))
    proposed = model.decode(codes,60*row['f'][2],old[:4],np.array(row['ref']),limits)
    result = grade(env,job,t,cut,np.concatenate((old[None],proposed)))
    for key in ('wins','hits'):
        np.testing.assert_array_equal(np.asarray(result[key])[:,0],np.asarray(row[key])[:,0])
    return dict(result,source=source,choice=choice,distance=float(dist))


def main():
    assert digest(ROOT/'PROTOCOL.md')==capture.LOCK
    out = ROOT/'trials.json.gz'
    if out.exists():
        raise FileExistsError(out)
    from . import braking_credit as job,intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    modules = (model,model.motor,direct,direct.practice,direct.practice.fit,capture,history,
               job,job.fork,job.engine,job.engine.access,job.engine.access.stand,
               job.engine.native,job.engine.native.advance,job.engine.native.advance.a,
               long,t,t.A,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E,body)
    manifest = ROOT/'capture.json'
    data = json.loads(manifest.read_text())
    assert all(digest(k)==v for k,v in data['pins'].items())
    files = {Path(__file__),manifest,*map(Path,data['pins']),long.C.L.F.CPP,
             body.MODEL,job.engine.forecast.optics.gap.DATA,*[Path(m.__file__) for m in modules]}
    bank,excluded,_ = direct.training(files)
    arm,shift = body.Arm(),job.engine.load_shift()
    archive = history.load(capture.SOURCE)['rows']
    with np.load(ROOT/'cuts.npz') as source:
        states = dict(source)
    core = min(os.sched_getaffinity(0))
    arena,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    rows = []
    env = (long,sim,arena)
    limits = hand.limits[:,:5]
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for i,row in enumerate(archive):
                assert row['card']['id'] not in excluded
                assert states['id'][i]==row['card']['id'] and states['shift'][i]==row['shift']
                assert states['tick'][i]==row['requests'][1]['tick']
                if cpu()>221:
                    break
                cut = cuts(hand,long,states,i)
                result = evaluate(env,job,t,cut,row,limits,bank,arm,shift)
                rows.append(result)
                w = np.array(result['wins'])
                print(i,result['id'],sum(result['hits'][0]),w[0].sum(),w.all(0).sum(),
                      w[:,result['selected']],round(cpu(),2),flush=True)
            for i,row in enumerate(rows):
                if cpu()>235:
                    break
                cut = cuts(hand,long,states,i)
                row['transfer'] = transfer(env,job,t,cut,rows,row,limits)
    finally:
        arena.close()
        stock.close()
    summary = dict(rows=rows,pins=pins(files),settings=model.SETTINGS.tolist(),
                   heights=HEIGHTS,limits=limits.tolist(),cpu=cpu())
    raw = json.dumps(summary,separators=(',',':'),allow_nan=False).encode()
    with out.open('xb') as stream:
        stream.write(gzip.compress(raw,compresslevel=4,mtime=0))
    print('finished',len(rows),cpu(),flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    main()
