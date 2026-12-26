"""CL1569. Attribute the effects of extra camera practice on a fixed motor."""
from copy import deepcopy
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import optical_uncertainty as rule, packet_calibration_archive as source
from .packet_calibration_archive import cal,archive

ROOT = Path('artifacts/cl1569_optical_practice')
LOCK = '3036c29d3dd9b5efc62c964eab5d9e09ea39ce8e3d0af15229543c0db1cc91d6'
EXTRA = {930:'cl930_pace_games/original/live-1.json.gz',1102:'cl1102_inward_play/original/live-0.json.gz'}
MODES = ('rolling','raw','n0','n23','n46','n69','n93','online','cold','reset',
         'radius','mean','rotated','label_free')


def restrict(sample,name):
    x,key = sample
    if name=='radius':
        return x,np.zeros_like(key)
    if name=='mean':
        return x,np.r_[1.,np.zeros_like(key[1:])]
    return sample


def training(games):
    examples = [(sample,np.asarray(label)) for *_,sample,label in source.examples(games)]
    assert len(examples)==93
    snapshots = {'n0':rule.Model()}
    fit = rule.Model()
    residuals = [label-sample[0] for sample,label in examples]
    controls = {k:rule.Model() for k in ('radius','mean','rotated')}
    for i,(sample,label) in enumerate(examples):
        fit.observe(sample,label)
        if i+1 in (23,46,69,93):
            snapshots[f'n{i+1}'] = deepcopy(fit)
        for name,m in controls.items():
            target = sample[0]+residuals[(i-46)%93] if name=='rotated' else label
            m.observe(restrict(sample,name),target)
    return {**snapshots,**controls}


def read(fit,old,sample):
    selected = dict(rolling=False,raw=True,label_free=rule.distance(old,sample[0])>1.)
    for name,m in fit.items():
        radius = m.radius()
        prediction = m.fit.predict(restrict(sample,name))
        selected[name] = radius is not None and rule.distance(old,prediction)>radius
    return selected


def panel_cases(panel,games,practice,cases):
    fit = dict(practice,online=deepcopy(practice['n93']),cold=rule.Model())
    for i,j,f,v,sample,label in source.examples(games):
        if j==0:
            fit['reset'] = rule.Model()
        if v['length']<=4:
            old = f+v['gain']*(v['weight']*np.array(v['delta']))
            chosen = read(fit,old,sample)
            r = cases.pop((panel,i,j))
            for key,mode in (('n93','frozen'),('online','guard'),('cold','cold')):
                assert chosen[key]==r['scores'][mode]['selected']
            used = [chosen[k] for k in MODES]
            yield dict(panel=panel,game=i,leg=j,id=r['id'],used=used,
                wins=[[win[2] if change else win[0] for change in used] for win in r['wins']])
        for name in ('online','cold','reset'):
            fit[name].observe(sample,label)


def score(rows):
    wins = np.array([r['wins'] for r in rows])
    active = np.array([r['used'] for r in rows])
    nominal,stable = wins[:,0],wins.all(1)
    summary = {}
    for k,name in enumerate(MODES):
        n,s = nominal[:,k],stable[:,k]
        first = {}
        for i,r in enumerate(rows):
            if active[i,k]:
                first.setdefault((r['panel'],r['game']),i)
        indices = list(first.values())
        summary[name] = dict(legal=int(n.sum()),stable=int(s.sum()),changed=int(active[:,k].sum()),
            different=int(sum(active[:,k]!=active[:,MODES.index('n93')])),
            gained=int(sum(n&~nominal[:,0])),lost=int(sum(~n&nominal[:,0])),
            stable_new=int(sum(s&~stable[:,0])),stable_lost=int(sum(~s&stable[:,0])),
            first_edits=len(first),before=int(nominal[indices,0].sum()),after=int(n[indices].sum()))
    return summary


def main():
    start = process_time()
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol)==LOCK
    paths = {k:archive.DATA/v for k,v in {**source.PANELS,**EXTRA}.items()}
    original = rule.ROOT/'results.json'
    files = {Path(__file__),protocol,original,*paths.values(),
             *[Path(m.__file__) for m in (rule,source,cal,archive,cal.cam)]}
    data = archive.read(original)
    assert tuple(data['roles'])==rule.MODES and rule.MODES[2]=='raw'
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    cases = {(r['panel'],r['game'],r['leg']):r for r in data['rows']}
    practice = training(archive.read(paths.pop(486))['games'])
    rows = []
    for panel,path in paths.items():
        rows.extend(panel_cases(panel,archive.read(path)['games'],practice,cases))
    assert not cases and len(rows)==73
    stats = {k:score([r for r in rows if (r['panel'] in EXTRA)==x])
             for k,x in (('development',False),('transfer',True))}
    for k,group in stats.items():
        print(k)
        for name,m in group.items():
            print(name,*m.values())
    radii = {k:m.radius() for k,m in practice.items()}
    print(radii)
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(stats=stats,rows=rows,pins=pins,roles=MODES,radii=radii,cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
