"""Matched physical load sensitivity, with gains and displaced returns."""
from pathlib import Path
import json
import numpy as np
from .payload import ROOT, LOADS, digest, base, read
from .stand_score import masks

PAIRS = [('original',name) for name in LOADS if name!='original']+[('heavy','handle')]


def load(role):
    meta = read(ROOT/f'{role}.json')
    assert all(digest(p)==h for p,h in meta['pins'].items())
    with np.load(ROOT/f'{role}.npz') as f:
        d = dict(f)
    assert d['win'].shape==(203,2)
    assert np.max(abs(d['tape']))<=.8
    assert abs(meta['settings']['mass']-sum(LOADS[role]))<1.e-10
    return d,meta


def sample(d):
    ticks = np.minimum(30,np.floor(d['eta']).astype(int)-2)
    assert ticks.min()>=1
    q = d['encoder'][np.arange(len(ticks)),:,ticks-1]
    app = d['approach']
    ok = np.isfinite(q).all(2)&((app[:,:,18]==0)|(app[:,:,0]*60>ticks[:,None]+1.e-8))
    return q,ok


def compare(arm,x,y,ids,b,one,two):
    q,r = x[0][ids,b],y[0][ids,b]
    good = x[1][ids,b]&y[1][ids,b]
    delta = arm.pose(r[good])[:,2]-arm.pose(q[good])[:,2]
    def med(v):
        return float(np.median(v)) if len(v) else None
    changed = {}
    for key in one:
        old,new = one[key][ids,b],two[key][ids,b]
        changed[key] = dict(first=int(old.sum()),second=int(new.sum()),
                            gained=ids[new&~old].tolist(),lost=ids[old&~new].tolist())
    return dict(**changed,missing=ids[~good].tolist(),height_mm=med(delta*1000),
                abs_mm=med(abs(delta)*1000),shoulder=med((r-q)[good,1]))


def qualify(panels):
    def changed(panel):
        z = panel['all']['paired']
        return len(z['gained'])+len(z['lost'])
    effect = changed(panels['rapid'])>=4 and changed(panels['other'])>=8
    height = all(max(panel[g]['abs_mm'] or 0. for g in ('higher','low'))>=10.
                 for panel in panels.values())
    return dict(effect=effect,height=height,advance=effect and height)


def report():
    from scripts.experimental import tt1065_rotary_transfer as vision
    arm = vision.Arm()
    meta = read(base.ROOT/'cases.json')
    low = np.array([r['low'] for r in meta['rows']])
    rapid = np.arange(len(low))<61
    inputs = {role:load(role) for role in LOADS}
    with np.load(base.DATA) as old:
        for key in ['win','stress']:
            np.testing.assert_array_equal(inputs['original'][0][key],old[key][:,:,-1])
    cpu = 0.
    trials = 0
    readings,flags = {},{}
    for role,(d,info) in inputs.items():
        for key in ('eta','q0','ref','tape'):
            np.testing.assert_array_equal(d[key],inputs['original'][0][key])
        readings[role] = sample(d)
        flags[role] = masks(d,slice(None))
        cpu += info['cpu']
        trials += int(d['win'].size+2*d['win'].sum())
    out = {}
    for first,second in PAIRS:
        contrast = out[first+'_'+second] = {}
        for b,name in enumerate(['clamp','stand']):
            panels = {}
            for lab,subset in [('rapid',rapid),('other',~rapid)]:
                panels[lab] = {
                    g:compare(arm,readings[first],readings[second],np.flatnonzero(group),b,
                              flags[first],flags[second])
                    for g,group in [('all',subset),('higher',subset&~low),('low',subset&low)]}
            contrast[name] = dict(panels=panels,**qualify(panels))
    return dict(contrasts=out,cpu=cpu,trials=trials,script=digest(Path(__file__)),arm=digest(vision.MODEL),
                inputs={name:digest(ROOT/f'{name}.json') for name in LOADS})


if __name__=='__main__':
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['cpu'],result['trials'])
    for test,pair in result['contrasts'].items():
        for mount,details in pair.items():
            print(test,mount,details['effect'],details['height'])
            for name,data in details['panels'].items():
                print(name,[(v['legal']['second'],v['paired']['second'],len(v['paired']['gained']),
                    len(v['paired']['lost']),round(v['height_mm'],1),round(v['abs_mm'],1),len(v['missing']))
                    for v in data.values()])
