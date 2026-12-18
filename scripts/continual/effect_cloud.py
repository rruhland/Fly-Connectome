"""CL469. Native-response teacher, never called by a player."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import late_axis as worker
from .late_axis import digest,_read,_write

ROOT = Path('artifacts/cl469_effect_cloud')
ROLES = ('original','both','velocity','radius','permuted')
PERMUTE = np.random.default_rng(469).permutation(5)
DESIGN = np.vstack([np.zeros(10)]+[s*np.eye(10)[j+5*int(w=='late')] for w,j,s in worker.PROBES])
UNITS = np.array([.8,.6,.7,.025])


def effect(v):
    return np.r_[v['exit'],v['radial']]/UNITS


def solve(outcomes,anchors,uid):
    available = np.array([v['hit'] for v in outcomes])
    if available.sum()<2:
        return np.zeros((4,10))
    x = DESIGN[available]
    y = np.stack([effect(v) for v in outcomes if v['hit']])
    # Other successes define the goal. No trial is picked by current reward.
    nearby = [v for key,v in anchors if key!=uid]
    center = np.median([v['position'] for v in outcomes if v['hit']],axis=0)
    points = np.stack([v['position'] for v in nearby])
    idx = np.argsort(np.linalg.norm((points-center)/[.25,.10,.10],axis=1),kind='stable')[:8]
    goal = np.mean([effect(nearby[i]) for i in idx],axis=0)
    # Give the factual observation extra leverage near zero.
    weights = np.where(np.any(x,axis=1),1.,6.)
    design = np.column_stack((np.ones(len(x)),x))
    w = design.T*weights
    fit = np.linalg.solve(w@design+np.diag([0.]+[.25]*10),w@y)
    intercept = y[0] if available[0] else fit[0]
    def inverse(cols):
        j = fit[1:,cols]
        rhs = (goal-intercept)[cols]
        z = j@np.linalg.solve(j.T@j+.25*np.eye(len(rhs)),rhs)
        return z/max(1.,np.linalg.norm(z)/2.)
    both = inverse(slice(None))
    return np.stack([both,inverse(slice(0,3)),inverse(slice(3,None)),both.reshape(2,5)[:,PERMUTE].ravel()])


def movement(u,clock,stride,coeff):
    delta = worker.perturb(u,clock,stride)[1:]-u
    # Interpolate the actually available signed increments in the feasible box.
    blocks = delta.reshape(10,2,46,5)
    changes = np.einsum('ij,jtk->itk',np.maximum(coeff,0.),blocks[:,1])
    changes += np.einsum('ij,jtk->itk',np.maximum(-coeff,0.),blocks[:,0])
    return np.concatenate([u[None],np.clip(u+changes,-.8,.8)])


def source(slot,files):
    anchors = []
    for i in range(2*(slot//2),2*(slot//2)+2):
        path = worker.ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        anchors.extend((r['id'],r['outcomes'][0]) for r in d['rows'] if r['outcomes'][0]['stable'])
        if slot==i:
            rows = d['rows']
    return rows,anchors


def run(slot):
    files = {Path(__file__)}
    rows,anchors = source(slot,files)
    log = []
    def generate(u,player,p,t,r):
        row = rows[len(log)]
        assert row['id']==p['card']['id'] and row['clock']==r['clock']
        np.testing.assert_array_equal(u,row['u'][0])
        z = solve(row['outcomes'],anchors,row['id'])
        log.append(z.tolist())
        return movement(u,r['clock'],player.limits[0,:5],z)
    write = worker._write
    def save(path,data):
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        assert len(log)==len(rows)
        write(path,dict(**data,coefficients=log))
    with patch.object(worker,'_write',save):
        worker.run(slot,ROOT,generate)


if __name__=='__main__':
    run(int(sys.argv[1]))
