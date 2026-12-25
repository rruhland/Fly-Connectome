"""CL1049. Infer a blade response using only the initial camera alignment."""
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import pending_lift as hold,body_clock as clock
from .pending_lift import base,fit,sim,load,score

ROOT = Path('artifacts/cl1049_empty_response')


def identify(q,frames,age):
    # Estimate both image axes together. The fitted projection of the
    # residual blade displacement must align with that of vertical motion.
    xyz = np.array(clock.coordinates(q))*1000
    ticks = np.arange(len(q))/30
    stamp,x,y = np.array(frames).T
    time = stamp-age*.001
    assert min(time)>=0 and max(time)<=ticks[-1]
    z = xyz[:,1]
    pixels = fit.camera.centered(np.array([x,y])).T
    coords = [fit.camera.centered(np.interp(time,ticks,u)) for u in xyz.T]
    candidates = []
    for w,d in fit.GRID:
        bend = fit.camera.centered(fit.signal(ticks,z,time,w,d))
        design = np.column_stack([*coords,bend])
        reg = np.diag([0.,0.,9.])
        _,vertical,extra = np.linalg.solve(design.T@design+reg,design.T@pixels)
        gain = float(np.clip(extra@vertical/max(vertical@vertical,1.e-10),0.,1.))
        a = np.column_stack([coords[0],coords[1]+gain*bend])
        residual = pixels-a@np.linalg.lstsq(a,pixels,rcond=None)[0]
        loss = float((residual**2).sum()+9*(extra@extra))
        candidates.append((loss,w,d,gain))
    _,w,d,gain = min(candidates)
    return dict(w=w,d=d,gain=gain)


def lesson(first):
    q = [v['encoder'] for v in first['warm']]
    return identify(q,first['calibration'],first['delay_ms'])


def check(rows,params,truth,table):
    out = []
    for r in rows:
        if not r['level']:
            continue
        ticks,z,_ = fit.camera.observe(r['trace'],0,2.,0.)
        entries = []
        for i,h in enumerate(r['contacts'][:3]):
            if not i or h['time']>ticks[-1]:
                continue
            pred = fit.reconstruct(ticks,z,h['time'],params,np.zeros(8),table)
            direct = truth[r['seed']]['direct'][i] if r['flex'] else 0.
            entries.append(dict(value=direct,order=i+1,**pred))
        out.append(dict(seed=r['seed'],flex=r['flex'],first=not r['offer'],entries=entries))
    return out


def summary(rows):
    return {s:fit.summary([r for r in rows if test(r)]) for s,test in (
        ('first',lambda r:r['first']),('later',lambda r:not r['first']),
        ('rigid',lambda r:not r['first'] and not r['flex']),('flex',lambda r:not r['first'] and r['flex']))}


def prospective(models,records):
    data = []
    for g in range(4):
        params = dict(empty=models[g],rotated=models[(g+2)%4])
        for r in sim.play.read(base.path(g)):
            if r['role']!='startup' or not r['level'] or not r['offer']:
                continue
            trace = r['trace']
            for j,stage in hold.choices(trace).items():
                old = records[r['seed']]['forecasts'][stage]
                assert old['i']==trace[j]['i']
                v = hold.predict(trace[:j+1],params)
                out = dict(empty=v['empty'],rotated=v['rotated'],bank=v['bank'],flight=old['values']['local'])
                data.append(dict(seed=r['seed'],stage=stage,held=old['held'],values=out))
    return data


def grade(data):
    return {s:{k:mean(abs(r['values'][k]-r['held']) for r in data if r['stage']==s)
               for k in data[0]['values']} for s in ('cue','confirmed')}


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    for m in (clock,hold):
        ref = load(m.ROOT/'results.json',files)
        files.update(map(Path,ref['pins']))
    records = {r['seed']:r for r in ref['rows']}
    truth = {v['seed']:v for v in load(fit.parent.ROOT/'results.json',files)['data'][base.ROOT.name]}
    table = np.mean(json.loads(fit.camera.lever.PRIOR.read_text()),axis=0)
    groups = [[r for r in sim.play.read(base.path(g)) if r['role']=='adapt'] for g in range(4)]
    models = [lesson(rows[0]) for rows in groups]
    rows = sum([check(v,p,truth,table) for v,p in zip(groups,models,strict=True)],[])
    parts = summary(rows)
    data = prospective(models,records)
    results = dict(parts=parts,models=models,rows=rows,forecasts=data,errors=grade(data),cpu=process_time()-start,
                   pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(results,allow_nan=False)+'\n')
    print(models,parts,results['errors'],results['cpu'])


if __name__=='__main__':
    main()
