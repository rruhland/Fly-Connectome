"""CL1487. Read the component of a contact pointing along the shaft."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import impact_frame as frame

ROOT = Path('artifacts/cl1487_shaft_impulse')
SOURCE = ROOT.parent/'cl373_tool_frame'
MOUNTS = ((0.,.10),(0.,-.10),(.075,-.075),(-.075,.075))


def tilt(records,model,swap=0):
    q = np.roll(np.array([r['q'][model['offset']] for r in records]),swap,axis=0)
    v = np.array([r['v'] for r in records])
    side = np.sign((frame.components(q,v,model['signs'])*np.exp(-1j*model['phase'])).real)
    pan = q[:,0]*model['signs'][0]
    pitch = q[:,1:4].sum(1)*model['signs'][1]
    radial = -np.sin(pan)*v[:,0]+np.cos(pan)*v[:,1]
    back = -np.cos(pitch)*radial-np.sin(pitch)*v[:,2]
    return np.arcsin(np.clip(back*side,-1.,1.))


def practice(files,model):
    records = []
    for name in frame.SOURCES:
        for g in frame.read(ROOT.parent/(name+'.json.gz'),files)['games']:
            offset = 0
            for p in g['points']:
                for r in g['requests']:
                    k = r['tick']-offset
                    if 0<=k<len(p['obs']):
                        observation = frame.encounter([(x,q) for _,x,q,_ in p['obs'][k:k+60]])
                        if observation:
                            records.append(observation)
                offset += len(p['obs'])
    assert len(records)==216
    return float(np.median(tilt(records,model)))


def main():
    start = process_time()
    path = frame.ROOT/'results.json'
    original = json.loads(path.read_text())
    assert all(frame.digest(k)==h for k,h in original['pins'].items())
    model = original['model']
    files = {Path(frame.__file__),Path(__file__),path,ROOT/'PROTOCOL.md'}
    bias = practice(files,model)
    print('bias',bias)
    groups = []
    for i,(roll,target) in enumerate(MOUNTS):
        archive = frame.read(SOURCE/f'live-{i}.json.gz',files)
        rows = []
        for r in archive['rows']:
            assert r['id'] not in original['ids']
            k = r['req'].get('tick')
            reading = None if k is None else frame.encounter([(x,q) for _,x,q,_ in r['obs'][k:k+60]])
            rows.append(dict(id=r['id'],paid=bool(r['side']),reading=reading))
        assert len(rows)==16
        obs = [r['reading'] for r in rows if r['reading']]
        x = tilt(obs,model)-bias
        v = tilt(obs,model,len(obs)//2)-bias
        index = 0
        for r in rows:
            if r['reading']:
                r.update(tilt=float(x[index]),permuted=float(v[index]))
                index += 1
        def mae(y):
            return float(np.mean(abs(y-target)))
        three = float(np.median(x[:3]))
        summary = dict(mount=[roll,target],n=len(x),mae=mae(x),permuted=mae(v),fixed=mae(.08*np.sign(x)),
                       first=float(x[0]),three=three,all=float(np.median(x)),
                       passed=bool(len(x)>=8 and target*three>0 and abs(three-target)<=np.deg2rad(2)))
        print(i,summary)
        groups.append(dict(summary=summary,rows=rows))
    doc = dict(passed=all(g['summary']['passed'] for g in groups),bias=bias,groups=groups,
               pins={str(k.resolve().relative_to(Path.cwd())):frame.digest(k) for k in sorted(files)},
               cpu=process_time()-start)
    with (ROOT/'results.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')
    print('screen',doc['passed'],doc['cpu'])


if __name__=='__main__':
    main()
