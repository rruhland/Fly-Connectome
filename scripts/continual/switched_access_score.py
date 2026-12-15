"""CL089. Separate planning time, achieved contact, paid returns and repeatability."""
from pathlib import Path
import numpy as np
from . import switched_access as a
from .switched_access import ROOT,_read,_write,digest

WINDOWS = ('earlier','near','later','any')


def load():
    files = {Path(__file__)}
    cpu = dict(capture=0.,screen=0.)
    rows = []
    for panel in range(2):
        for slot in range(4):
            for label,budget in [('cuts','capture'),('access','screen')]:
                path = ROOT/f'{label}-{panel}-{slot}.json'
                files.add(path)
                meta = _read(path)
                assert all(digest(k)==h for k,h in meta['pins'].items())
                cpu[budget] += meta['cpu']
            with np.load(path.with_suffix('.npz')) as f:
                rows.append(dict(f))
    d = {k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
    return d,cpu,files


def availability(index,category,paid,n):
    have = np.zeros((n,3),bool)
    np.logical_or.at(have,(index,category),paid)
    return np.c_[have,have.any(1)]


def comparison(mask,baseline,options):
    gained = mask[:,None]&options&~baseline[:,None]
    lost = mask[:,None]&~options&baseline[:,None]
    return dict(old=int(baseline[mask].sum()),teacher=options[mask].sum(0).tolist(),
                gained=gained.sum(0).tolist(),lost=lost.sum(0).tolist(),
                additions=np.flatnonzero(gained[:,0]).tolist(),
                unique=np.flatnonzero(gained[:,-1]&~options[:,0]).tolist())


def measures(d):
    won,test = d['survived'],d['tested']
    contact = d['approach'][:,18]==1.
    forward = contact&(d['exit'][:,3]>0)
    end = won[:,[0,4,8]].all(1)
    assert test[:,4].all() and not np.any(won&~test)
    assert np.all(test[:,[0,8]]==won[:,4:5]) and np.all(test[:,[1,2,3,5,6,7]]==end[:,None])
    assert not (won[:,4]&~forward).any()
    return dict(contact=contact,forward=forward,legal=won[:,4],stable=end,all_nine=won.all(1))


def summarize(d):
    orig = d['original']
    alt = ~orig
    row = np.cumsum(orig)-1
    idx = row[alt]
    n = int(orig.sum())
    assert n==len(set(map(tuple,d['index'])))==42
    np.testing.assert_array_equal(d['index'][orig][row],d['index'])
    base = d['approach'][orig,0]
    assert np.isfinite(base).all()
    planned = a.early.window(60*(d['target'][alt,0]-base[idx]))
    actual = a.early.window(60*(d['approach'][alt,0]-base[idx]))
    assert np.bincount(idx*3+planned).max()<=16
    panel = d['index'][orig,0]
    high = d['forecast'][orig,1]>1.04
    shallow = d['depth'][orig]<1.1
    trial = measures(d)
    contact = trial['contact'][orig]
    win = trial['legal'][orig]
    miss = ~contact&~d['fixture'][orig]
    assert np.isfinite(d['approach'][trial['contact'],0]).all()
    for k,(expected,total,deep) in enumerate([(23,11,8),(19,7,5)]):
        mask = panel==k
        assert mask.sum()==expected and win[mask].sum()==total and (mask&~shallow).sum()==deep
    trial['actual_stable'] = trial['stable']
    trial['actual_all_nine'] = trial['all_nine']
    options = {k:availability(idx,actual if k.startswith('actual') else planned,y[alt],n) for k,y in trial.items()}
    gap = 1000*(d['pre'][orig,:3]-d['approach'][orig,4:7])
    nrm = d['approach'][orig,7:10].copy()
    nrm *= np.sign(nrm[:,1:2])
    speed = np.sum(nrm*d['pre'][orig,6:9],axis=1)
    cases = []
    for j in range(n):
        typ = ('legal' if win[j] else 'fixture' if d['fixture'][orig][j] else 'miss' if miss[j] else
               'forward' if trial['forward'][orig][j] else 'nonforward')
        cases.append(dict(index=d['index'][orig][j].tolist(),launch=int(d['launch'][orig][j]),outcome=typ,
                   gap_mm=gap[j].tolist(),depth=float(d['depth'][orig][j]),height=float(d['forecast'][orig][j,1]),
                   normal_speed=float(speed[j]),original_stable=bool(trial['stable'][orig][j]),
                   planned=options['stable'][j,:3].tolist(),achieved=options['actual_stable'][j,:3].tolist()))
    masks = dict(all=panel>=0,shallow=shallow,deep=~shallow,shallow_high=shallow&high,shallow_low=shallow&~high,
                 miss=miss,failed_contact=contact&~win,shallow_miss=miss&shallow)
    for i in (0,1):
        key = 'cl08'+str(7+i)
        masks[key] = panel==i
        masks[key+'_shallow'] = (panel==i)&shallow
    groups = {}
    for name,m in masks.items():
        missed = m&miss
        groups[name] = dict(n=int(m.sum()),failures={k:sum(q['outcome']==k for j,q in enumerate(cases) if m[j])
                          for k in ('miss','fixture','nonforward','forward')},
                          above=int((missed&(gap[:,2]>0)).sum()),
                          gap_mm=np.median(gap[missed],axis=0).tolist() if missed.any() else None,
                          **{k:comparison(m,y[orig],options[k]) for k,y in trial.items()})
    advance = all(groups[k]['stable']['gained'][0]>=2 for k in ('cl087_shallow','cl088_shallow'))
    return dict(groups=groups,cases=cases,advance=advance,nominal=int(len(row)),trials=int(d['tested'].sum()),
                static_error_mm_deg=(d['geometry'][orig,1:].max(0)*[1000,1]).tolist(),columns=list(WINDOWS))


def witness(d):
    errors = []
    for z in np.flatnonzero(d['original']):
        panel,slot,i,j,k = d['index'][z]
        p = _read(a.cap.source(panel,slot,i))['points'][j]
        v = p['placements']['delivered'][k].get('near_contact')
        assert d['survived'][z,4]==p['credit'][k]['legal']
        assert bool(v)==bool(d['approach'][z,18])
        if not v:
            continue
        dt = v['time']-p['windows'][k]['t']/60
        assert abs(dt-d['approach'][z,0])<1.e-8
        if p['credit'][k]['legal']:
            e = next(r for r in p['events'] if r.get('collider')=='learner_racket' and r['time']>=v['time'])
            errors.append(float(np.max(abs(d['exit'][z,2:5]-e['velocity']))))
    assert len(errors)==18 and max(errors)<1.e-6
    return max(errors)


def report():
    d,cpu,files = load()
    return dict(**summarize(d),max_win_departure_error=witness(d),cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['nominal'],r['trials'],r['static_error_mm_deg'],r['cpu'])
    for key,z in r['groups'].items():
        print(key,z['n'],z['failures'],z['stable']['old'],z['stable']['gained'],z['stable']['lost'],
              z['all_nine']['gained'],z['actual_all_nine']['gained'])
