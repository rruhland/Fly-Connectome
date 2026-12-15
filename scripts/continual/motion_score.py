"""CL057. Compare requested, estimated and measured reach under load."""
import numpy as np
from pathlib import Path
from . import motion_response as m
from .live_score import _read,_write,digest


def report():
    stats = _read(m.ROOT/'checks.json')
    assert all(digest(f)==v for f,v in stats['pins'].items())
    with np.load(m.DATA) as f:
        data = dict(f)
    h = data['high']
    assert h.sum()==5 and len(stats['controls'])==21
    assert all(not stats['controls'][i]['hit'] for i in data['index'])
    obs = data['response']
    app = data['approach']
    assert (app[:,:,0]*60>data['tick'][:,None]).all()
    assert np.isfinite(obs).all()
    d = obs-obs[:,:1]
    goal = data['lesson'][:,None,:]
    direction = goal/np.linalg.norm(goal,axis=-1,keepdims=True)
    progress = np.sum(d[:,:,:3]*direction,axis=-1)
    residual = np.linalg.norm(goal-d[:,:,:3],axis=-1)
    degrees = np.rad2deg(np.arccos(np.clip((obs[:,:,3:6]*obs[:,:1,3:6]).sum(-1),-1,1)))
    hit = app[:,:,18]>0
    distance = np.linalg.norm(app[:,:,1:4]-app[:,:,4:7],axis=-1)
    paired = data['win']&data['stress'].all(-1)
    probes = data['probes']
    slopes = (probes[:,:15]-probes[:,15:])/.4
    prediction = np.einsum('ndj,nkd->nkj',np.nan_to_num(slopes),data['coef'])
    expected = np.linalg.norm(goal-prediction[:,:,:3],axis=-1)
    results = {}
    for k,name in enumerate(m.ROLES):
        def mid(metric):
            return float(np.median(metric[h,k]))
        results[name] = dict(high_hit=int(hit[h,k].sum()),hit=int(hit[:,k].sum()),
            legal=int(data['win'][:,k].sum()),paired=int(paired[h,k].sum()),
            target_mm=1000*mid(residual),estimated_mm=1000*mid(expected),along_mm=1000*mid(progress),
            center_mm=1000*mid(distance),degrees=mid(degrees),speed_change=mid(d[:,:,6]),
            raised=int((d[h,k,2]>0).sum()),closer=int((distance[h,k]<distance[h,0]).sum()))
    return dict(results=results,advance=results['inverse']['paired']>=2,
                wins_in_probes=int(data['probe_win'].sum()),missing=int((~np.isfinite(probes).all(2)).sum()),
                cpu=stats['cpu'],controls=stats['controls'],error_mm=(1000*residual).tolist(),
                translation_mm=(1000*d[:,:,:3]).tolist(),distance_mm=(distance*1000).tolist(),
                degrees=degrees.tolist(),speeds=obs[:,:,6].tolist(),
                pins={str(f):digest(f) for f in (m.ROOT/'checks.json',Path(__file__).resolve().relative_to(Path.cwd()))})


if __name__=='__main__':
    d = report()
    _write(m.ROOT/'results.json',d)
    for name,v in d['results'].items():
        print(name,{k:round(x,2) for k,x in v.items()})
    print(d['cpu'],d['advance'],d['wins_in_probes'],d['missing'])
