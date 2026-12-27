"""CL1765. Independent batch reenactment and timing uncertainty."""
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import drive_choice as trial, lift_archive_rule as rule
from . import table_observer_score as audit, prior_challenge as films
from . import readiness_margin as archive, strike_revision as common
from .drive_choice import ROOT, MODES, run, train
from .table_observer_score import src, check

ACTORS = ('prior','cell','select','inverse','frozen')


def verify(i, mode, files):
    g = trial.group(i)
    f, p = ROOT/f'cost-{mode}-{i}.json', trial.path(i,mode)
    rec = json.loads(f.read_bytes())
    assert src.pins(list(map(Path,rec['pins']))) == rec['pins']
    r, = audit.read(p)
    assert r['seed'] == trial.FIRST+i and r['offer']==0
    assert r['angle'] == trial.profile(i)[0] and r['level'] == trial.profile(i)[4]
    assert tuple(map(len,(r['warm'],r['idle'],r['prefix']['prep'],r['trace']))) == (1,10,60,75)
    bank = audit.initial(r)
    state = bank['table']
    np.testing.assert_allclose(r['local_body'],rule.fit.key(state)[:,2],rtol=0,atol=1.e-10)
    timing = audit.roster.ROOT/f'cost-flex-{g}.json'
    files.extend([timing,f,p])
    clock = json.loads(timing.read_bytes())['receipts'][0]
    with trial.config(i):
        with (audit.sim.config(),audit.sim.active.config(),audit.roster.config(),
              patch.object(audit.baseline,'OFFERS',[0])):
            frames, = rec['receipts']
            audit.old.check_age(frames,clock,trial.profile(i)[3])
            audit.stop.timing.verify(r,frames,audit.gap.clock(g))
            removed = audit.baseline.masks([r],rec['log'],g)
        with patch.object(audit.audit,'REPLAY',check.replay_script(g)):
            actuator = audit.audit.receipts([r],audit.roster.alternate(g))
            end = audit.stop.settle([r],audit.roster.alternate(g))
    proof = dict(removed=removed,actuator=actuator,cpu=rec['cpu'])
    if mode=='prior' or not any(t.get('driveChange') for t in r['trace']):
        proof.update(audit.verify([r],mode,state))
    return r, proof, end, state


def mechanics(i, row, constants):
    g = trial.group(i)
    adapter = SimpleNamespace(condition=lambda *_:trial.condition(i,'prior',[]),
                              curves=lambda _:trial.curves(i))
    return films.mechanical_start(adapter,archive,constants,g,row)


def validate(play, simulate, i, r, mode, state, p, w):
    f = films.film(trial.group(i),p,r,mode,archive.sim)
    e = train.films.film.example(f, r, 'recent', w)
    e.update(p=[p],setup=train.fit.law.calibration('constant',p[109],2.,0.))
    j = dict(prior=0, cell=3, frozen=5)[mode]
    gain = rule.policies(state,rule.load())[j]
    baseline = train.fit.baseline(e)
    features = trial.library.rates(baseline,gain[None])
    m = state[None].copy()
    u, q = play(p,e,features,m,learning='fixed' if mode=='frozen' else 'carry',detail=True)
    common.validate(e,u)
    np.testing.assert_array_equal(u[0],e['tape'],err_msg=str(r['seed']))
    np.testing.assert_allclose(q[0,:,:3],[t['measured'][1:4] for t in r['trace'][16:]],
                               rtol=0,atol=1.e-8)
    k = f['start']
    if k is not None:
        for a,t in enumerate(e['frames']):
            q0 = q[0,k+a]
            np.testing.assert_allclose(q0[3:6],t['rateReadout']['body'],atol=1.e-8,rtol=0)
            np.testing.assert_array_equal(q0[6:9],t['encoder'])
            u0 = u[0,k+a-1,1:4]
            v0 = u0-u[0,k+a-2,1:4]
            new = features[0,a,2::11]-baseline[a,2::11]
            new += gain[2]*v0/8.+gain[3]*np.clip((u0-q0[6:9]/run.STEP)/16.,-2.,2.)
            assert ('driveChange' in t) == bool(gain.any())
            np.testing.assert_allclose(new,t.get('driveChange',[0.]*3),atol=1.e-8,rtol=0)
    n, high = common.grade(simulate,e,u)
    actual = simulate(p,u,e['setup'])[0]
    np.testing.assert_allclose(actual[actual[:,3]>0,:5],np.array(f['expected']).reshape(-1,5),
                               rtol=0,atol=1.e-7)
    assert check.count(r,45)==n[6,0] and check.count(r,50)==high[6,0]
    return dict(phases=n[:,0],high_phases=high[:,0],floor=int(n.min()),strong=int(high.min()),
                decisions=len(e['frames']),film=f)


def one(i, files, constants, play, simulate, w):
    g = trial.group(i)
    batch, proof, ends = {},{},{}
    for mode in MODES if i<24 else ('select',):
        r,proof[mode],ends[mode],state = verify(i,mode,files)
        batch[mode] = [r]
    key = rule.ready_speed(state)
    assert abs(key-trial.choice(state)) < 1.e-12
    fast = bool(rule.choose(state)[1])
    if i>=24:
        assert r['level'] is None and not any(t['started'] for t in r['trace'])
        return dict(seed=r['seed'],level=None,proof=proof,fast=fast,key=key)
    p = mechanics(i,batch['prior'][0],constants)
    with trial.config(i):
        item, = check.compare(g,batch,ends)
    item.update(proof=proof,fast=fast,key=key)
    for mode in MODES:
        item[mode].update(validate(play,simulate,i,batch[mode][0],mode,state,p,w))
    item['select'] = item['cell' if fast else 'prior']
    item['inverse'] = item['prior' if fast else 'cell']
    return item


def inputs():
    return [*trial.sources(),Path(__file__),*run.sources(),archive.JS,archive.sim.CPP,
            archive.sim.FIT,archive.fork.CONTACT,archive.sim.base.SCRIPT,
            *(Path(m.__file__) for m in (rule,common,archive,films,check,check.check,audit,
              audit.parts,audit.parts.main,audit.study,audit.study.practice,audit.sim,
              audit.audit,audit.audit.motion,audit.roster,audit.stop,audit.baseline,audit.old,
              audit.stop.timing,archive.sim,archive.sim.base,archive.sim.reach,train.films.film,
              train.fit,train.fit.motor,train.fit.prior,train.fit.timing))]


def block(a,b):
    files = inputs()
    constants = archive.sim.constants()
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    with train.fit.runtime() as (play,simulate):
        rows = [one(i,files,constants,play,simulate,w) for i in range(a,b)]
    cpu = trial.base.gap.job.base.cpu()+sum(x['cpu'] for r in rows for x in r['proof'].values())
    data = dict(rows=rows,pins=src.pins(files),cpu=cpu)
    with (ROOT/f'check-{a}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,default=lambda v:v.tolist()).encode(),mtime=0))
    print('verified',a,b,cpu,flush=True)


if __name__=='__main__':
    block(*map(int,sys.argv[1:]))
