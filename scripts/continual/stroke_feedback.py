"""CL268. Score public observations after motion, before the next award."""
from pathlib import Path
from time import process_time
import numpy as np
from . import impact_readout as optical,range_trials as trial
from .range_trials import motor,cap,capture,_read,_write,digest

ROOT = Path('artifacts/cl268_stroke_feedback')


def read(arm,shift,start,ticks,packets,stop):
    trace = ticks[:stop-start+1]
    packets = [(j,x) for j,x in packets if start<=j<=stop]
    assert all(x[4]>.85 for _,x in packets)
    m = optical.encounter(arm,shift,trace)
    t = float(m['time']) if m else None
    estimates = [None,None]
    if m:
        y,_ = optical.labels(t,start,packets)
        estimates = [v.tolist() if np.all(np.isfinite(v)) else None for v in y[:2]]
    return dict(time=t,cross=bool(m and m['entered']),packets=len(packets),estimate=estimates)


def grade(obs,p,k,d,i):
    hit = bool(d['approach'][i,0,18])
    legal = p['credit'][k]['legal']
    lo,hi = p['windows'][k]['t'],p['credit'][k]['t']+1
    events = [e for e in p['events'] if lo<e['step']<=hi]
    contact = [e for e in events if e['kind']=='contact' and e['side']==1]
    exit = [e for e in events if e['kind']=='separation' and e['collider']=='learner_racket']
    assert bool(contact)==hit
    y = d['award'][i]
    assert legal==y[0,0] and (hit or not legal)
    errors = [None,None]
    dt = None
    if contact and obs['time'] is not None:
        dt = lo+obs['time']-60*contact[0]['time']
    if exit:
        v = np.array(exit[0]['velocity'])
        assert d['departure'][i,0,1]==1
        np.testing.assert_allclose(v,d['departure'][i,0,2:5],rtol=0.,atol=1.e-8)
        errors = [None if z is None else float(np.linalg.norm(v-z)) for z in obs['estimate']]
    a,b = d['departure'][i,:2]
    pair = (d['approach'][i,:2,18]==1).all() and a[1]==b[1]==1
    effect = float(np.linalg.norm(a[2:5]-b[2:5])) if pair else None
    return dict(launch=int(d['launch'][i]),leg=k,legal=legal,hit=hit,exit=bool(exit),
                terminal=None if legal else p['events'][-1].get('reason'),time_error=dt,
                different=bool((y[:,0]!=legal).any()),robust=bool(y.all(1).any()),branch_change=effect,
                errors=errors,public=obs)


def load(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update([body.MODEL,optical.gap.DATA,optical.gap.ROOT/'checks.json'])
    files.update(Path(m.__file__) for m in (body,motor,motor.path,motor.cam,motor.prior,cap,capture,trial,
                                             optical,optical.gap,optical.gap.optical.pass_check))
    assert _read(optical.gap.ROOT/'checks.json')['pins'][str(optical.gap.DATA)]==digest(optical.gap.DATA)
    with np.load(optical.gap.DATA) as f:
        shift = f['shift']
    arm = body.Arm()
    player = motor.Motor(False)
    panels = []
    data = []
    for j in range(2):
        path = trial.ROOT/f'trial-{j}.json'
        files.update((path,path.with_suffix('.npz')))
        assert all(digest(k)==v for k,v in _read(path)['pins'].items())
        with np.load(path.with_suffix('.npz')) as f:
            data.append({k:f[k][f['mode']==0] for k in f.files})
        panels.append([])
    for panel,path,g in capture.games(files):
        d = data[panel]
        for p in g['points']:
            for k,w in enumerate(p['windows'][1:],1):
                i = len(panels[panel])
                tick,h = cap.index(p,k)
                assert (p['card']['id'],k)==(d['launch'][i],d['leg'][i])
                u,j,f = player.choose(h['x'],h['q'],h['ref'])
                n = min(len(w['ticks']),32)+w['t']-tick
                assert j==d['source'][i]
                np.testing.assert_array_equal(f,d['forecast'][i])
                np.testing.assert_array_equal(u[:n],d['commands'][i,0,:n])
                np.testing.assert_array_equal(u[:n],np.array(p['actions'][tick:tick+n])[:,:5])
                obs = read(arm,shift,w['t'],w['ticks'],w.get('outgoing',[]),p['credit'][k]['t'])
                panels[panel].append(grade(obs,p,k,d,i))
    assert [len(p) for p in panels]==[55,30]
    return panels


def summary(rows):
    def med(seq):
        a = [x for x in seq if x is not None]
        return float(np.median(a)) if a else None
    def part(s):
        return dict(n=len(s),cross=sum(r['public']['cross'] for r in s),forward=sum(r['public']['packets']>0 for r in s),
                near=sum(r['time_error'] is not None and abs(r['time_error'])<=2 for r in s),
                estimates=[sum(r['public']['estimate'][j] is not None for r in s) for j in range(2)],
                errors=[med(r['errors'][j] for r in s) for j in range(2)],different=sum(r['different'] for r in s),
                stable=sum(r['robust'] for r in s))
    faults = [r for r in rows if not r['legal']]
    a = dict(wins=part([r for r in rows if r['legal']]),failed=part([r for r in faults if r['hit']]),
             misses=part([r for r in rows if not r['hit']]),recoverable=part([r for r in faults if r['different']]),
             unresolved=part([r for r in faults if not r['different']]),all=part(rows))
    a['change'] = med(r['branch_change'] for r in rows)
    a['pass_gate'] = all(a[k]['n'] and a[k]['estimates'][1]*2>=a[k]['n'] for k in ('recoverable','failed')) and (
        a['all']['errors'][1] is not None and a['all']['errors'][1]<a['change'])
    return a


def report():
    files = {ROOT/'PROTOCOL.md',Path(__file__)}
    a,b = load(files)
    panels = [summary(a),summary(b)]
    return dict(rows=[a,b],panels=panels,pooled=summary(a+b),advance=all(p['pass_gate'] for p in panels),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    start = process_time()
    r = report()
    _write(ROOT/'results.json',dict(r,cpu=process_time()-start))
    print(r['advance'])
    for p in [*r['panels'],r['pooled']]:
        print(p['pass_gate'],p['change'])
        for k,v in p.items():
            if isinstance(v,dict):
                print(k,*v.values())
