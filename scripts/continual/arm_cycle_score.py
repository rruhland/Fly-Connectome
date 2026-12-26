"""CL1249. Rebuild preparation evidence, response fits, motion and outcomes."""
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np
from . import arm_cycle as run,session_play_score as replay,setup_match
from .arm_cycle import ROOT,ROLES
from .body_cross_score import original,linear,paired,sim,earlier,blend,prior,count
from .cross_axis import STEP

ACTUATOR = Path(__file__).with_name('cycle_actuator.cjs')
GAINS = Path('artifacts/cl696_desk_response/results.json')
PLANT = Path('scripts/continual/recall_plant.cjs')


def matrices(table):
    source = prior.independently()['mean'].reshape(3,8)
    return setup_match.choices(table['mean'],source)


def readings(rows):
    return (np.array([t['issued'][1:4] for t in rows]),
            np.array([t['encoder'][1:4] for t in rows]))


def selection(history,bank):
    role = history[0]['role']
    initial = setup_match.evaluate(*readings(history[0]['warm']),bank)
    used = initial['expanded']
    assert history[0]['association']['best']==used
    p = {k:float(k==used) for k in bank}
    choices = [used]
    for r in history[1:]:
        u,q = readings(r['prefix']['prep'])
        u -= r['idle'][-1]['issued'][1:4]
        result = setup_match.evaluate(u,q,bank)
        note = r['trace'][0]['association']
        loss = result['loss']
        a = {k:np.exp(-20*(x-min(loss.values()))/STEP) for k,x in loss.items()}
        if role=='recall':
            a = {k:x*(.8*p[k]+.2/len(bank)) for k,x in a.items()}
        p = {k:x/sum(a.values()) for k,x in a.items()}
        for k in bank:
            assert abs(note['loss'][k]-loss[k])<1.e-10
            assert abs(note['probability'][k]-p[k])<1.e-9
        active = bool(u.any())
        # JS enumerates integer property keys first, including on exact ties.
        keys = ('102','201','210','reference','mean','021','wrong')
        best = max(keys,key=p.get) if active else used
        if role in ('fresh','recall'):
            used = best
        assert note['active']==active and note['best']==best and note['used']==used
        choices.append(used)
    return choices


def dense(history,arms):
    bank = matrices(arms['broad'])
    choices = selection(history,bank)
    role = history[0]['role']
    start = np.linalg.inv(arms['broad']['P'])
    fits = {k:(start.copy(),start@w.ravel()) for k,w in bank.items()}
    last = None
    sent = np.zeros(3)
    x = np.zeros((3,8))
    counts = []
    for r,k in zip(history,choices,strict=True):
        precision,target = fits[k]
        w = np.linalg.solve(precision,target)
        before = r['warm']+r['idle']+r['prefix']['prep']
        updates = 0
        for i,t in enumerate(before+r['trace']):
            q = np.array(t['encoder'] if i>=len(before) else t['encoder'][1:4])
            u = np.array(t['issued'][1:4])
            design = (np.eye(3)[:,:,None]*x[:,None,:]).reshape(3,24)
            if i>=len(before):
                np.testing.assert_allclose(t['pred'],design@w,rtol=0,atol=1.e-9)
            learn = role!='startup' or (not r['offer'] and i<len(before))
            if learn and last is not None and x.any():
                precision += design.T@design
                target += design.T@(q-last)
                w = np.linalg.solve(precision,target)
                updates += 1
            if i>=len(before) and t['readout']:
                np.testing.assert_allclose(t['readout']['weights'],w.reshape(3,8),rtol=0,atol=1.e-9)
            x[:,1:] = x[:,:-1].copy()
            x[:,0] = u-sent
            last,sent = q,u
        counts.append(updates)
    return counts


def curve(u,alt,gains):
    # Direct convolution of request increments with the step response at
    # each sample, from the original command in degrees.
    delta = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    knots = np.arange(10)
    result = []
    for j in range(3):
        axis = 1-j if alt and j<2 else j
        shape = np.interp(np.arange(len(u))+.04,knots,np.r_[0,gains[axis]])
        result.append(np.convolve(delta[:,j],shape)[:len(u)])
    return np.vstack((np.zeros(3),np.stack(result,axis=1)[:-1]))


def check_body(history,alt):
    rows = [t for r in history for t in r['warm']+r['idle']+r['prefix']['prep']+r['trace']]
    assert len(rows)==110+9*145
    full = np.array([t['issued'] for t in rows])
    # The signed perturbation is driven by the same public request history
    # independently of response order. Extract it from the unmodified plant.
    result = json.loads(subprocess.check_output(['node',PLANT,'alternate' if alt else 'original'],
                         input=json.dumps(full.tolist())+'\n',text=True))
    disturbance = np.subtract(result['plus' if history[0]['sign']==1 else 'minus'],result['quiet'])
    y = np.array([t['measured'] for t in rows])-disturbance
    gains = json.loads(GAINS.read_text())['gain']
    a,b = [curve(full[:,1:4],v,gains) for v in (alt,not alt)]
    ratio = np.zeros(len(y))
    for j,sign in [(3,1),(6,-1)]:
        i = 110+145*j
        assert np.all(full[i:i+10]==full[i-1])
        t = np.clip((np.arange(len(y))-i)/10,0,1)
        ratio += sign*(3*t*t-2*t*t*t)
    predicted = a+(b-a)*ratio[:,None]
    # At exact half-count boundaries the order of floating operations matters.
    assert np.max(abs(predicted-y[:,1:4]))<=STEP/2+1.e-9
    np.testing.assert_allclose(y[:,[0,4]],np.array(result['quiet'])[:,[0,4]],atol=1.e-9,rtol=0.)


def verify(g):
    start = process_time()
    with (patch.object(replay.score.audit,'PLANT',ACTUATOR),
          patch.multiple(original,run=run,ROLES=ROLES),
          patch.object(original.panel.continuous,'dense',dense),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    for role in ROLES:
        history = [r for r in rows if r['role']==role]
        blend.check([dict(r,role='fresh') for r in history])
        check_body(history,run.alternate(g))
        assert not any(t['started'] for t in history[-1]['trace'])
        if role!='startup':
            assert history[0]['trace']==rows[0]['trace']
    return (*result[:-1],process_time()-start)


def by_offer():
    path = ROOT/'results.json'
    d = json.loads(path.read_text())
    details = {k:[] for k in ROLES}
    for g in range(4):
        for r in sim.play.read(run.path(g)):
            j,k = r['offer'],r['role']
            expected = '102' if run.alternate(g) ^ (3<=j<=5) else 'mean'
            used = r['trace'][0]['association']['used'] if j else r['association']['best']
            hold = np.array([t['measured'] for t in r['idle']+r['prefix']['prep'][:1]])
            movement = np.diff(hold,axis=0)
            details[k].append(dict(seed=r['seed'],offer=j,expected=expected,used=used,
                                   correct=expected==used,travel=float(abs(movement).sum()),
                                   peak=float(abs(movement).max())))
    stats = {}
    for k,records in details.items():
        s = {}
        for phase,indices in dict(first=[0],before=[1,2],switch=[3],during=[4,5],restore=[6],after=[7]).items():
            samples = [r for r in records if r['offer'] in indices]
            selected = [r for r in d['groups'][k] if r['offer'] in indices]
            s[phase] = dict(**count(selected),correct=sum(r['correct'] for r in samples),
                            travel=float(np.mean([r['travel'] for r in samples])),peak=max(r['peak'] for r in samples))
        stats[k] = s
    d.update(association=details,phases=stats)
    path.write_text(json.dumps(d,allow_nan=False)+'\n')


def main():
    parent = run.prior.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),ACTUATOR,
             PLANT,GAINS,ROOT/'PROTOCOL.md',parent,*map(Path,json.loads(parent.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,{},'blend')
    by_offer()


if __name__=='__main__':
    main()
