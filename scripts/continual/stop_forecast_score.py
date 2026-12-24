"""CL887. Forecast from public channels first, then grade on interrupted branches."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import stop_forecast as study, motion_quality as motion
from .stop_forecast import prior, ROOT, ROLES
from .wrist_return_score import digest


def queued(x, weights):
    """Remaining displacement if no new increment arrives. Latest change at age one."""
    assert x.shape == weights.shape == (3,8)
    dq = np.zeros((15,3))
    for age in range(1,8):
        dq[age-1] = np.sum(x[:, :-age]*weights[:, age:], axis=1)
    return np.cumsum(dq,axis=0)


def peak(q):
    return float(np.linalg.norm(q,axis=1).max())


def blank():
    return np.zeros((24,24)), np.zeros(24)


def seed(state, memory, role):
    p = prior.donor.prior(state, 'cold' if role in ('cold','cold_reset') else 'broad')
    a = np.linalg.inv(p['P'])
    b = a @ p['mean']
    if role in ('carry','rotated','cold'):
        order = np.arange(24)
        if role == 'rotated':
            order = np.roll(order, -8)
        a += memory[0][order][:,order]
        b += memory[1][order]
    return a,b


def predict(encoders, sent, state, memory, reduce=peak):
    # Forecast at t using the encoder at t and commands strictly before t.
    # Only observed factual transitions are retained across offers.
    initial = {k: seed(state,memory,k) for k in ROLES if k not in ('stationary','frozen')}
    g,b = blank()
    fixed = np.asarray(state['broad']['mean']).reshape(3,8)
    x = np.zeros((3,8))
    predictions = []
    for i, q in enumerate(encoders):
        if i:
            x[:,1:] = x[:,:-1].copy()
            x[:,0] = sent[i-1]-(sent[i-2] if i>1 else 0.)
            design = (np.eye(3)[:,:,None]*x[:,None,:]).reshape(3,24)
            g += design.T @ design
            b += design.T @ (q-encoders[i-1])
        w = {k:np.linalg.solve(a+g,h+b).reshape(3,8) for k,(a,h) in initial.items()}
        pred = {k:reduce(queued(x,v)) for k,v in w.items()}
        predictions.append((dict(pred, frozen=reduce(queued(x,fixed)),stationary=reduce(np.zeros((15,3)))), w['reset']))
    return predictions, (memory[0]+g,memory[1]+b)


def measure(q):
    q = np.asarray(q)
    assert q.shape == (16,3)
    speed = 30*np.diff(q,axis=0)
    return dict(peak=peak(q-q[0]), path=float(np.linalg.norm(speed, axis=1).sum()/30),
                turns=sum(motion.reversals(v) for v in speed.T))


def assemble(state):
    data = []
    banks = {}
    for row,(meta,tape) in zip(study.read(ROOT/'branches.json.gz'),study.episodes(),strict=True):
        assert all(row[k]==v for k,v in meta.items())
        key = meta['g'],meta['role']
        enc = np.asarray([t['encoder'] for t in tape])
        issued = np.asarray([t['issued'][1:4] for t in tape])
        pred, banks[key] = predict(enc, issued, state, banks.get(key,blank()))
        checks = []
        for i,q in zip(meta['cuts'],row['q'],strict=True):
            if tape[i]['readout']:
                np.testing.assert_allclose(pred[i][1],tape[i]['readout']['weights'],rtol=0,atol=1e-10)
            np.testing.assert_array_equal(q[0],tape[i]['measured'][1:4])
            checks.append(dict(i=i, **measure(q), forecast=pred[i][0]))
        data.append(dict(**meta,checks=checks))
    return data


def metrics(rows, take=None):
    out = []
    for r in rows:
        c = r['checks'][:take]
        if not c:
            continue
        y = np.array([t['peak'] for t in c])
        delta = np.array([[t['forecast'][k] for k in ROLES] for t in c])-y[:,None]
        out.append((r['seed'],np.abs(delta).mean(0),np.maximum(-delta,0).max(0),
                    [y.mean(),np.mean([t['path'] for t in c]),np.mean([t['turns'] for t in c])]))
    ids,mae,under,actual = map(np.array,zip(*out,strict=True))
    def by_role(x):
        return dict(zip(ROLES,x.tolist(),strict=True))
    removal = mae-mae[:,:1]
    return dict(n=len(ids), calls=sum(len(r['checks'][:take]) for r in rows),
                mae=by_role(mae.mean(0)),under_max=by_role(under.max(0)),
                advantage_without_best=by_role((removal.sum(0)-removal.max(0))/(len(ids)-1)),
                observed=dict(zip(('peak','path','turns'),actual.mean(0).tolist(),strict=True)))


def score(rows):
    plain = [r for r in rows if r['role']=='plain']
    later = [r for r in plain if r['j']>0]
    temporal = [r for r in rows if r['role']=='temporal']
    paired = [r for r in plain if r['j']<2]
    assert [r['seed'] for r in paired] == [r['seed'] for r in temporal if r['j']<2]
    d = dict(later=metrics(later),early=metrics(later,5),opening=metrics([r for r in plain if not r['j']]),
             plain=metrics(paired),temporal=metrics(temporal))
    a = d['later']
    errors = a['mae']
    d['passed'] = (all(errors['carry'] <= .9*errors[k] for k in ('reset','cold','frozen'))
                   and errors['carry'] < errors['rotated'] and
                   all(a['advantage_without_best'][k] > 0 for k in ('reset','cold','frozen','rotated')))
    return d


def main():
    start = process_time()
    data = assemble(json.loads(prior.donor.STATE.read_text()))
    result = score(data)
    print(result['later'], result['passed'])
    files = [Path(__file__),Path(study.__file__),study.SCRIPT,ROOT/'PROTOCOL.md',ROOT/'branches.json.gz',
             Path(prior.__file__),Path(prior.donor.__file__),Path(motion.__file__),prior.donor.STATE,
             *[z.path(g) for z in (prior,prior.job) for g in range(4)],
             *[Path('scripts/continual')/(name+'.cjs') for name in
               ('recall_plant','recorded_motion','repeat_settling','delayed_contacts','desk_response')]]
    result.update(rows=data,hashes={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
