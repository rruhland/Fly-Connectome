"""CL044. Cross-archive anticipation and earlier probe retention."""
import json
from pathlib import Path
import numpy as np
from .anticipation import ROOT,DATA,Memory,N,ROLES,digest,read,base,early

BLOCKS = {'practice':np.arange(N),'before':np.arange(N,2*N),
          'test':np.arange(2*N,N+61),'after':np.arange(N+61,2*N+61)}


def check(d):
    m = Memory()
    for name,block in BLOCKS.items():
        expected = np.arange(N,61) if name=='test' else np.arange(N)
        np.testing.assert_array_equal(d['index'][block],expected)
        for i in block:
            goal = m.predict(d['x'][i],d['raw'][i])
            np.testing.assert_allclose(d['goal'][i],goal,atol=1.e-12)
            if name in ('practice','test'):
                m.update(d['x'][i],d['raw'][i],d['actual'][i],d['win'][i],d['index'][i])
    for role in ('ordinary','immediate','frozen'):
        j = ROLES.index(role)
        for key in ['tapes','win','stress']:
            np.testing.assert_array_equal(d[key][BLOCKS['before'],j],d[key][BLOCKS['after'],j])
    assert not (d['stress']&~d['win'][:,:,None]).any()


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as src:
        d = dict(src)
    check(d)
    ids = d['index']
    rows = read(base.ROOT/'cases.json')['rows'][:61]
    low = np.array([r['low'] for r in rows])[ids]
    launch = np.array([r['launch'] for r in rows])[ids]
    cases = early.load()[0]
    for i,j in enumerate(ids):
        tape = d['tapes'][i,:,:8]
        lead = cases[j]['cue_lead']
        assert not np.ptp(tape[:,:8-lead],axis=0).any()
        assert not np.ptp(tape[:,:,[0,3,4]],axis=0).any()
    win = d['win']
    paired = d['stress'].all(2)
    a = ROLES.index('carry')

    def block_stats(idx):
        result = {}
        for j,role in enumerate(ROLES):
            same = paired[idx,0]
            current = paired[idx,j]
            dz = d['height'][idx,j]-d['height'][idx,0]
            angle = d['commit'][idx,j,1]-d['commit'][idx,0,1]
            finite = np.isfinite(dz)
            err = np.linalg.norm(d['actual'][idx,j]-d['goal'][idx,j],axis=1)
            result[role] = dict(legal=int(win[idx,j].sum()),paired=int(current.sum()),
                gained=ids[idx[current&~same]].tolist(),lost=ids[idx[~current&same]].tolist(),
                height_mm=float(np.nanmedian(dz)*1000) if finite.any() else None,
                missing=int((~finite).sum()),shoulder_rad=float(np.median(angle)),
                forecast_mae=float(err.mean()) if j else None)
        extra = ~paired[idx,0]&paired[idx].any(1)
        result['additional'] = ids[idx[extra]].tolist()
        return result
    panels = {k:block_stats(v) for k,v in BLOCKS.items()}
    test = BLOCKS['test']
    for name,ii in [('first5',test[:5]),('high',test[~low[test]]),('low',test[low[test]])]:
        panels[name] = block_stats(ii)
    gaps = {}
    for role in ('immediate','reset','frozen','wins','faults'):
        j = ROLES.index(role)
        gain = paired[test,a].astype(int)-paired[test,j].astype(int)
        key = max(np.unique(launch[test]),key=lambda k:gain[launch[test]==k].sum())
        gaps[role] = dict(net=int(gain.sum()),remove=int(key),remaining=int(gain[launch[test]!=key].sum()))
    t = panels['test']
    def pair(panel,role):
        return panels[panel][role]['paired']
    available = len(panels['high']['additional'])>=3
    passed = (available and pair('test','carry')>=pair('test','ordinary')+2
              and t['carry']['legal']>=t['ordinary']['legal']
              and pair('low','carry')>=pair('low','ordinary')
              and all(v['net']>0 for v in gaps.values())
              and all(gaps[r]['remaining']>0 for r in ('immediate','reset','frozen'))
              and pair('after','carry')>=pair('before','carry')-1)
    return dict(panels=panels,gaps=gaps,available=available,advance=passed,
                cpu=meta['cpu'],script=digest(Path(__file__)),
                trials=int(2*win.size+2*win.sum()))


if __name__=='__main__':
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['available'],out['advance'],out['cpu'],out['trials'],out['gaps'])
    for name,d in out['panels'].items():
        print(name,d['additional'],[(d[k]['legal'],d[k]['paired']) for k in ROLES])
