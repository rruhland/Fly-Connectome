"""CL1683. Overestimate compatible openings by interval arithmetic on fixed cues."""
import json
from hashlib import sha256
from pathlib import Path
import time
import numpy as np

from . import early_material as check
from .early_material import ROOT, BASE, STEP, GRID, GROUPED, read, PANELS, STAGES

WEIGHTS = ROOT.parent/'cl1600_monotone_drive/fit.json'


def advance(state, origin, base, variation, a, b, cap):
    """Rows are alternative, joint, position, velocity. No arm dynamics."""
    alt, axis, u, v = state.T
    total = u+origin[axis]
    def capacity(room):
        return np.minimum(room,(room+4)//2)
    lo = np.maximum(np.maximum(-cap,v-7),-capacity(34+np.minimum(u,total)))
    hi = np.minimum(np.minimum(cap,v+7),capacity(34-np.maximum(u,total)))
    # If clipping sends an output to the bottom (top) boundary there
    # is no lower (upper) requirement on its unrounded value.
    d = np.arange(-8,9)[:,None]
    common = base[axis]+.32*v-.1*u
    left = np.maximum(common-variation,np.where(d==lo,-np.inf,d-.5-np.minimum(a,b[alt])))
    right = np.minimum(common+variation,np.where(d==hi,np.inf,d+.5-np.maximum(a,b[alt])))
    # Include both endpoints for conservative handling of half integers.
    k,j = np.nonzero((d>=lo)&(d<=hi)&(left<=right+1.e-8))
    step = k-8
    result = np.column_stack([alt[j],axis[j],u[j]+step,step])
    return np.unique(result,axis=0)


def possibilities(film, times, early, w, reference):
    alt, axis = np.indices((len(early),3))
    state = np.column_stack([alt.ravel(),axis.ravel(),np.zeros((alt.size,2),int)])
    origin = np.rint(np.array(film['prefix']['origin'][1:4])/STEP).astype(int)
    tables = {}
    for t in film['trace']:
        if not t['choice']:
            continue
        i = t['i']
        if i in times.values():
            possible = np.zeros_like(alt,bool)
            possible[state[:,0],state[:,1]] = True
            alive = np.flatnonzero(possible.all(1)).tolist()
            assert reference in alive
            for stage in STAGES:
                if times[stage]==i:
                    tables[stage] = alive
        if i == times['revision']:
            break
        c, op = t['choice'], t['opening']
        assert c['ratio']==.55 and c['period'] is None
        h = c['originalH']
        s = np.clip((op['rise']/op['ratio']-2.1)/.35,-1.5,1.5)
        z = np.exp(-.5*((np.clip(h,-25,11)-np.arange(10,-25,-2))/1.55)**2)
        b = z @ w / z.sum()
        x = np.array([-1,0,1])
        nominal = b[0]+s*b[1]-(2/3)*b[3]+origin/14*b[4]+x*b[5]+abs(x)*b[6]
        phi = np.exp(-.5*((h-np.array([8.,5.,2.]))/1.6)**2)
        delta = early @ phi / max(1.,phi.sum())
        cap = 4 if t['visionBound']['age']>.120-1/30 else 8
        state = advance(state,origin,nominal,1.5*abs(b[2]),delta[reference],delta,cap)
    assert set(tables)==set(STAGES)
    return tables


def main():
    report = ROOT/'results.json'
    files = [Path(__file__),Path(check.__file__),ROOT/'BOUND.md',report,BASE,GRID,GROUPED,WEIGHTS]
    data = json.loads(report.read_bytes())
    assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in data['pins'].items())
    early = np.array(read(BASE)['early'])
    w = np.array(json.loads(WEIGHTS.read_bytes())['models']['free']['w']).reshape(-1,8)
    prior = {r['seed']:r['table'] for r in read(GROUPED)['setup']['rows']}
    grid = {r['seed']:r for r in read(GRID)['rows']}
    rows = []
    for panel in ('switch','gentle'):
        folder,mode = PANELS[panel]
        films = {r['seed']:r for g in range(4) for r in read(ROOT.parent/folder/f'{mode}-{g}.json.gz')}
        for r in data['results'][panel]:
            k = r['seed']
            a = prior[k]['tree']['choice'][0]
            if panel=='gentle':
                test = possibilities(films[k],r['times'],early,w,grid[k]['choices'][0][0])
                for j in STAGES:
                    assert set(r['options'][j])<=set(test[j])
            options = possibilities(films[k],r['times'],early,w,a)
            score = np.array(grid[k]['grid']).min((0,1)).max(-1)
            limits = {j:int(score[ids].max()) for j,ids in options.items()}
            assert int(score[a])==r['late']
            rows.append(dict(seed=k,a=a,weakMiss=not r['strong'] and r['tree']==0,
                             limits=limits,options=options,late=r['late']))
    groups = {}
    for name,sub in [('all',rows),('weakMiss',[r for r in rows if r['weakMiss']])]:
        groups[name] = {j:[sum(r['limits'][j] for r in sub),sum(r['limits'][j]>0 for r in sub),
                           sum(len(r['options'][j])>1 for r in sub)] for j in STAGES}
        groups[name]['late'] = [sum(r['late'] for r in sub),sum(r['late']>0 for r in sub)]
    print(groups)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    with (ROOT/'bound.json').open('x') as f:
        json.dump(dict(groups=groups,rows=rows,pins=pins,cpu=time.process_time()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
