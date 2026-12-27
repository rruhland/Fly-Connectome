"""CL1715. Independent command and posterior replay, matched controls."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np

from . import plant_switch_score as score, predictive_switch as gate, routed_play as sim
from .plant_switch_score import check,read,baseline,roster,job
from .routed_play import ROOT,MODES,base,src


def start(states,keys,prior):
    p = np.ones(len(keys)+1)
    if keys:
        p *= .1/len(keys)
        p[-2] = .9
    return gate.Scratch([states[k] for k in keys]+[prior],p)


def history(rows,mode):
    prior = gate.source.initial()
    states = {}
    fresh = 0
    for row in rows:
        keys = list(states)
        scratch = start(states,keys,prior)
        if mode!='blind':
            prep = row['prefix']['prep']
            q = np.array([r['encoder'][1:4] for r in prep])
            u = np.array([r['issued'][1:4] for r in [row['idle'][-1],*prep[:-1]]])
            scratch.run(np.diff(u,axis=0),q)
            scratch.x.fill(0.)
        probs = [gate.weights(scratch.logs)]
        active = [t for t in row['trace'] if t['started']]
        if not active:
            yield dict(selected=None,signals=[],probs=[],errors=[])
            continue
        q = np.array([t['encoder'] for t in active])
        u = np.array([t['issued'][1:4] for t in [dict(issued=row['prefix']['origin']),*active[:-1]]])
        signals,errors = [],[]
        for j in range(len(active)):
            b = gate.source.body(scratch.w)
            signals.append(probs[-1]@b)
            if j+1<len(active):
                pred = scratch.predict(u[j+1]-u[j])
                delta = q[j+1]-q[j]
                errors.append(float(np.mean(abs(pred-delta))/gate.STEP))
                scratch.observe(delta)
                probs.append(gate.weights(scratch.logs))
        idx = int(scratch.logs.argmax())
        labels = keys+[fresh]
        chosen = labels[idx]
        if chosen==fresh:
            fresh += 1
        if chosen in states:
            del states[chosen]
        states[chosen] = scratch.state(idx)
        if len(states)>(1 if mode=='recent' else gate.MAX):
            del states[next(iter(states))]
        yield dict(selected=chosen,keys=labels,signals=np.array(signals).tolist(),
                   probs=np.array(probs).tolist(),errors=errors)


def pooled(rows):
    # Hold the recorded actions fixed for a separate forecast comparison.
    session = job.law.Session('instant')
    for r in rows:
        session.begin()
        errors = []
        last = None
        u = np.array(r['prefix']['origin'][1:4])
        for t in r['trace']:
            if not t['started']:
                continue
            q = np.array(t['encoder'])
            if last is not None:
                errors.append(float(abs(session.profile.model.predict(session.taps)-(q-last)).mean()/gate.STEP))
            body = session.read(q)
            if t['choice']:
                np.testing.assert_allclose(body,t['rateReadout']['body'],atol=1.e-8,rtol=0)
            now = np.array(t['issued'][1:4])
            session.accept(now-u)
            u,last = now,q
        yield dict(errors=errors)


def verify(rows,mode):
    outcomes = list(history(rows,mode))
    for row,rec in zip(rows,outcomes,strict=True):
        active = [t for t in row['trace'] if t['started']]
        np.testing.assert_allclose(rec['probs'],[t['assignment'] for t in active],rtol=0,atol=2.e-8)
    signals = iter(x for rec in outcomes for x in rec['signals'])
    parent = job.law.Session
    class Session(parent):
        def read(self,encoder):
            # Reconstruct CL1705's independent local state as well as the new readout.
            super().read(encoder)
            return next(signals)
    with patch.object(job.law,'Session',Session):
        proof = check.verify(rows,'prior')
    assert next(signals,None) is None
    proof['ordinary_updates'] = proof.pop('updates')
    proof.update(assignments=outcomes)
    return proof


def block(g):
    files = [Path(m.__file__) for m in (sim,score,check,gate,gate.source,baseline,score.stop,
                score.audit,score.repeat,score.old,score.past,score.past.values,score.past.study,
                score.past.job.law,score.past.run)]
    timing = roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    parent = base.ROOT/f'check-{g}.json'
    reference = json.loads(parent.read_bytes())
    assert src.pins(list(map(Path,reference['pins'])))==reference['pins']
    files.extend([Path(__file__),timing,parent,Path(roster.__file__),Path(score.count.__code__.co_filename)])
    proof,batch,ends = {},{},{}
    for k in base.MODES:
        files.append(base.path(g,k))
        batch[k] = read(files[-1])
        ends[k] = [r[k]['end'] for r in reference['rows']]
    forecasts = {'prior':list(pooled(batch['prior']))}
    cost = 0.
    for mode in MODES:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        cost += rec['cpu']
        batch[mode] = rows = read(p)
        proof[mode] = verify(rows,mode)
        forecasts[mode] = list(history(batch['prior'],mode))
        stats,ends[mode] = score.certify(g,mode,rows,rec,clock,sim)
        proof[mode].update(stats)
    checks = score.compare(g,batch,ends)
    for row,prior in zip(checks,reference['rows'],strict=True):
        for mode in base.MODES:
            assert row[mode]['hits']==prior[mode]['hits']
    for k in ('route','recent'):
        assert [t['issued'] for t in batch[k][0]['trace']]==[t['issued'] for t in batch['route'][0]['trace']]
    assert checks[0]['blind']['diff'] is None
    print('verified',g,flush=True)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,common=forecasts,cpu=cost+score.past.job.base.cpu(),
                       pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    modes = (*base.MODES,*MODES)
    stats = score.report(rows,modes)
    contrasts = {k:baseline.contrast(rows,'route',k) for k in modes if k!='route'}
    forecast = {}
    for k in ('prior',*MODES):
        errors = [r['errors'] for d in data for r in d['common'][k][:-1]]
        assert len(errors)==24 and all(errors)
        forecast[k] = {}
        for n in (1,5,None):
            vals = np.array([np.mean(e[:n]) for e in errors]).reshape(4,6)
            forecast[k][str(n)] = dict(mean=float(vals.mean()),offers=vals.mean(0).tolist(),
                                       groups=vals.mean(1).tolist())
        print(k,forecast[k]['5'])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,forecast=forecast,
                   cpu=sum(d['cpu'] for d in data)+score.past.job.base.cpu(),
                   pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
