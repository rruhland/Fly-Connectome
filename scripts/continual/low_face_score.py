"""CL093. Count actual outcomes by planned face radius, excluding proof controls."""
from pathlib import Path
import numpy as np
from . import low_face as h
from .low_face import ROOT,a,_read,_write,digest


def count(d,mask):
    hit = d['approach'][:,18]==1
    forward = hit&(d['exit'][:,3]>0)
    win = d['survived'][:,4]
    robust = d['survived'].all(1)
    assert not (win&~forward).any()
    return dict(n=int(mask.sum()),hit=int(hit[mask].sum()),forward=int(forward[mask].sum()),
                legal=int(win[mask].sum()),robust=int(robust[mask].sum()))


def verify(n,k,j,rows,d,limits,raw,arm):
    assert tuple(d['key'])==k
    np.testing.assert_allclose(d['approach'][0],raw['approach'][j],atol=1.e-10,rtol=0.)
    np.testing.assert_array_equal(d['survived'][0],raw['survived'][j])
    h.source.measures(d)
    assert abs(d['commands']).max()<=.8 and d['commands'].shape[1:]==(32,5)
    area = np.zeros(len(d['commands']),int)
    cursor = 1
    proposals = []
    for rec in rows:
        t = np.asarray(rec['target'])
        z = np.r_[t[7:12],t[0],t[19]]
        p,eq,cond,_,_ = h.evaluate(arm,d['path'],raw['q'][j],limits,z)
        np.testing.assert_allclose(p,t,atol=1.e-9,rtol=0.)
        margin = h.constraint(rec['mode'])
        assert abs(eq)<=1.e-6 and min(cond[:len(margin)]-margin)>=-1.e-6
        assert (limits[1,:5]<=t[7:12]).all() and (limits[2,:5]>=t[7:12]).all()
        selected = rec['mode']!='geometry' and t[18]<=.076 and rec['check'][0]>=-.003
        assert selected==(rec['offset'] is not None)
        trial = None
        if selected:
            assert rec['offset']==cursor
            sl = slice(cursor,cursor+6)
            area[sl] = 1+int(t[18]>.065)
            cursor += 6
            mask = np.zeros(len(area),bool)
            mask[sl] = True
            trial = count(d,mask)
            gap = d['pre'][sl,:3]-d['approach'][sl,4:7]
            normals = d['approach'][sl,7:10]
            radii = np.linalg.norm(np.cross(gap,normals),axis=1)
            trial['actual_radius_mm'] = (radii*1000).tolist()
            trial['delta_ticks'] = ((d['approach'][sl,0]-t[0])*60).tolist()
        proposals.append(dict(mode=rec['mode'],radius_mm=t[18]*1000,shoulder_spare=t[8]-limits[1,1],
                              clearance_mm=rec['check'][0]*1000,trial=trial))
    assert cursor+int(n==19)==len(area)
    if n==19:
        assert d['survived'][-1].all()
    minima = {mode:min((r['radius_mm'] for r in proposals if r['mode']==mode),default=None) for mode in h.BANDS}
    return dict(case=n,launch=int(raw['launch'][j]),minima=minima,proposals=proposals,inner=count(d,area==1),
                edge=count(d,area==2),either=count(d,area>0),trials=int(d['tested'].sum()))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    raw,_,_ = h.source.load()
    cases = h.cases(raw)
    assert len(cases)==15
    files = {Path(__file__),Path(h.__file__),body.MODEL}
    old = _read(h.source.ROOT/'results.json')['cases']
    below = [i for i,q in enumerate(old) if q['outcome']=='miss' and q['height']<=1.04 and q['gap_mm'][2]<0]
    assert below==[1,2,7,19,30,36]
    records = {}
    cpu = 0.
    for panel,slot in sorted(set(k[:2] for k in cases)):
        src = ROOT/f'job-{panel}-{slot}.json'
        files.add(src)
        job = _read(src)
        assert all(digest(p)==v for p,v in job['pins'].items())
        cpu += job['cpu']
        arm = body.Arm()
        a.adapt(arm,a.cap.PANEL[panel].ANGLES[slot])
        with np.load(h.source.ROOT/f'cuts-{panel}-{slot}.npz') as data:
            limits = data['limits']
        for record in job['rows']:
            n = record['case']
            assert n not in records
            with np.load(ROOT/f'case-{n}.npz') as f:
                d = dict(f)
            k = tuple(d['key'])
            assert cases[k][0]==n and k[:2]==(panel,slot)
            records[n] = verify(n,k,cases[k][1],record['proposals'],d,limits,raw,arm)
    assert len(records)==len(cases)
    groups = {}
    for label,ids in (('below',below),('legal',[i for i in records if old[i]['outcome']=='legal']),
                      ('all',sorted(records))):
        metrics = {}
        for part in ('inner','edge','either'):
            each = [records[i][part] for i in ids]
            metrics[part] = dict(totals={k:sum(r[k] for r in each) for k in each[0]},
                 covered={k:[i for i,z in zip(ids,each,strict=True) if z[k]] for k in each[0]})
        groups[label] = metrics
    gains = sorted(set(groups['below']['either']['covered']['robust'])-{19})
    return dict(criterion=dict(edge=records[7]['edge']['robust']>0,advance=len(gains)>=2),gains=gains,
                groups=groups,cases=[records[k] for k in sorted(records)],cpu=cpu,
                trials=sum(r['trials'] for r in records.values()),
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    s = report()
    _write(ROOT/'results.json',s)
    print(s['criterion'],s['trials'],s['cpu'])
    for z in s['cases']:
        print(z['case'],[None if y is None else round(y,2) for y in z['minima'].values()],z['either'])
