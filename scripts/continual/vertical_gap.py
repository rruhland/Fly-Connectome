"""CL095. Audit one-pass optical forecasts and observed vertical tracking."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import switched_access_score as prior, switched_capture as cap, support as b
from . import face_entry as entry, flight_memory as m
from .live_score import _read, _write, digest

ROOT = Path('artifacts/cl095_vertical_gap')
Y = -1.53
ROLES = ('carry','frozen','cold','wins','faults')


def predict(tracks, flight):
    estimates = np.stack([flight(x)[:3] for x in tracks])
    estimates[:,2] = 4*(estimates[:,2]-np.arange(2,-1,-1)/60)
    return estimates[-1],np.median(estimates,axis=0)


def decompose(predicted, seen, q, ref):
    """Positions in m, time coordinate scaled by 4 as in CL019."""
    t,T = predicted[2]*15,seen[2]*15
    ix = np.arange(len(q))
    assert 0<=min(t,T)<=max(t,T)<=ix[-1]
    earlier,later = np.interp([t,T],ix,ref)
    actual = np.interp(T,ix,q)
    parts = np.array([seen[1]-predicted[1],predicted[1]-earlier,earlier-later,later-actual])
    np.testing.assert_allclose(parts.sum(),seen[1]-actual,atol=1e-12)
    return 1000*np.r_[parts,parts.sum()]


def native_check(flight,pt,w,k,time,pre):
    """Diagnostic only. Validate by matching the last pre-approach ball position."""
    bounce = pt['placements']['delivered'][k]['near_bounce']
    evt = next(e for e in pt['events'] if e['time']>=bounce['time'] and
               e.get('collider')=='table' and e['kind']=='separation')
    v = flight.path(*(evt[key] for key in ('ball','velocity','spin')),1,bounced=True,horizon=.85)
    v[:,0] += evt['time']-w['t']/60
    at = np.argmin(abs(v[:,0]-time+flight.dt))
    error = np.linalg.norm(v[at,1:4]-pre)
    assert error<1e-8
    j = np.flatnonzero(v[:,2]<=Y)[0]
    assert 0<j<=at
    a,z = v[j-1:j+1]
    point = a+(Y-a[2])/(z[2]-a[2])*(z-a)
    return [point[1],point[3],4*point[0]],error


def samples():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt37_opponent as live, tt29_partner_fast as native
    from scripts.experimental import tt1065_rotary_transfer as body, tt1730_approach_history as opt
    d,_,files = prior.load()
    results = prior.ROOT/'results.json'
    cases = _read(results)['cases']
    files.update([results,body.MODEL,entry.DATA,b.DATA,ROOT/'PROTOCOL.md',Path(native.__file__).with_suffix('.cpp')])
    files.update(Path(i.__file__) for i in (body,opt,live,native,b,cap,m))
    arm = body.Arm()
    with np.load(entry.DATA) as f:
        shift = f['shift'][2]
    with np.load(b.DATA) as f:
        old = dict(f)
    rows = []
    def add(src,j,k,name,n,forecast):
        files.add(src)
        pt = _read(src)['points'][j]
        w = pt['windows'][k]
        seq = w['ticks']
        tracks = [u['x'] for u in w['pre'][-2:]+seq[:1]]
        np.testing.assert_allclose(opt.flight(tracks[2]),forecast,atol=1e-10)
        basic,median = predict(tracks,opt.flight)
        base,key = m.features(tracks[0],tracks[-1])
        t = next(i for i,o in enumerate(seq) if o['x'] and o['x'][1]<=Y)
        assert seq[t]['x'][4]<-.85 and seq[t-1]['x']
        seen = m.crossing(seq[t-1]['x'],seq[t]['x'],t)
        row = dict(panel=name,n=n,launch=pt['card']['id'],paid=pt['credit'][k]['legal'],
                   single=basic.tolist(),median=median.tolist(),base=base.tolist(),key=key.tolist(),
                   seen=seen.tolist(),vz=[x[5] for x in tracks])
        rows.append(row)
        return row,pt,w
    for n,(panel,_,i,j,k) in enumerate(old['index']):
        folder = b.PANELS[panel][1]
        path = folder/f'fixed-{i:02}.json.gz'
        files.add(folder/'fixed.json')
        assert _read(folder/'fixed.json')['files'][i]==digest(path)
        row,_,_ = add(path,j,k,'practice',n,old['forecast'][n])
        assert row['launch']==old['launch'][n]
    arena = live.arena()
    flight = native.NativeBallFlight(arena)
    for n,h in enumerate(np.flatnonzero(d['original'])):
        a,slot,i,j,k = d['index'][h]
        row,pt,w = add(cap.source(a,slot,i),j,k,'cl087' if a==0 else 'cl088',n,d['forecast'][h])
        assert row['launch']==d['launch'][h] and cases[n]['index']==d['index'][h].tolist()
        assert row['paid']==d['survived'][h,4]
        target,err = native_check(flight,pt,w,k,d['approach'][h,0],d['pre'][h,:3])
        q,ref = [arm.pose([t[field] for t in w['ticks']])[:,2]+shift for field in ('q','ref')]
        gap = decompose(row['single'],row['seen'],q,ref)
        row.update(native=target,check_m=err,gap=gap.tolist(),final=cases[n]['gap_mm'][2],
                   outcome=cases[n]['outcome'],order=[int(x) for x in (i,slot,j,k)] if a else [n])
    rows[41:] = sorted(rows[41:],key=lambda r:(r['panel'],r['order']))
    return rows,files


def replay(rows):
    models = {k:m.Residual(14) for k in ROLES}
    predictions = []
    for r in rows:
        key,base = np.array(r['key']),np.array(r['base'])
        practice = r['panel']=='practice'
        if not practice:
            pred = {k:r[k] for k in ('single','median','base')}
            pred.update({k:(base+model.predict(key)).tolist() for k,model in models.items()})
            predictions.append(pred)
        for name,model in models.items():
            if (practice and name!='cold') or (not practice and name in ('carry','cold','wins' if r['paid'] else 'faults')):
                model.observe(key,np.subtract(r['seen'],base))
    return predictions


def score(rows):
    pred = replay(rows)
    train = {r['launch'] for r in rows if r['panel']=='practice'}
    test = [r for r in rows if r['panel']!='practice']
    assert len(rows)==83 and len(test)==42 and not train.intersection(r['launch'] for r in test)
    labels = np.array([r['panel'] for r in test])
    masks = dict(all=labels!='practice',cl087=labels=='cl087',cl088=labels=='cl088',
                 excluding=np.array([r['n']!=13 for r in test]))
    assert [a.sum() for a in masks.values()]==[42,23,19,41]
    def metrics(target):
        truth = np.stack([r[target] for r in test])
        data = {}
        for name in (*pred[0],'seen'):
            err = abs(np.stack([r[name] for r in (test if name=='seen' else pred)])-truth)*[1000,1000,250]
            data[name] = {k:dict(mean=v.mean(0).tolist(),median=np.median(v,axis=0).tolist())
                          for k,a in masks.items() for v in [err[a]]}
        return data
    parts = np.array([r['gap'] for r in test])
    final = np.array([r['final'] for r in test])
    outcome = np.array([r['outcome'] for r in test])
    groups = dict(miss=outcome=='miss',contact=~np.isin(outcome,['miss','fixture']),fixture=outcome=='fixture')
    audit = {k:dict(n=int(a.sum()),mean_abs=abs(parts[a]).mean(0).tolist(),
                    median_abs=np.median(abs(parts[a]),axis=0).tolist(),
                    sign_match=int((parts[a,-1]*final[a]>0).sum())) for k,a in groups.items()}
    return dict(public=metrics('seen'),native=metrics('native'),parts=audit)


def run():
    start = process_time()
    with patch.object(m,'Y',Y):
        rows,files = samples()
    data = score(rows)
    files.add(Path(__file__))
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in sorted(files)}
    _write(ROOT/'results.json',dict(cpu=process_time()-start,pins=pins,rows=rows,**data))


if __name__=='__main__':
    run()
