"""CL1232. Check online evidence, both candidate actions and the bounded mixture."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import response_blend as run,after_motion_score as earlier
from .response_blend import ROOT,ROLES,BANK
from .after_motion_score import original,linear,paired,old,sim


def fraction(ratio,mode,fit):
    if ratio is None or mode=='equal':
        return .5
    score = -np.square(np.asarray(fit['mu'])-ratio)/(2*fit['variance'])
    weight = np.exp(score-score.max())
    return weight[0]/weight.sum()


def check(rows):
    model = json.loads(BANK.read_text())
    lesson = None
    for r in rows:
        k = r['role']
        prior = lesson if k!='fresh' else None
        old_u = origin = np.asarray(r['prefix']['origin'][1:4])/linear.STEP
        delta = np.zeros(3)
        for t in r['trace']:
            note = t['readout']
            assert 'early' not in (note or {})
            x = old.point(t,old_u,origin,delta,prior)
            now = np.asarray(t['issued'][1:4])/linear.STEP
            m = t['blend']
            assert (m is None)==(x is None)
            if x:
                alpha = fraction(t['effect']['ratio'] or prior,k,model)
                assert abs(alpha-m['alpha'])<1.e-10
                change = old.increment(x,True)
                np.testing.assert_allclose(m['x'],x,rtol=0,atol=1.e-10)
                np.testing.assert_allclose(m['change'],change,rtol=0,atol=1.e-9)
                u = old_u-origin
                low = np.maximum(-34,u-8)
                high = np.minimum(34,u+8)
                desire = u+np.array(note['change'])/linear.STEP if note else u*.75
                a = np.clip(np.floor(u+change+.5),low,high)
                b = np.clip(np.floor(desire+.5),low,high)
                np.testing.assert_array_equal(np.asarray(m['b'])/linear.STEP,b)
                blend = np.clip(np.floor(b+alpha*(a-b)+.5),low,high)
                np.testing.assert_array_equal(now,np.clip(origin+blend,-34,34))
            delta,old_u = now-old_u,now
        lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),lesson)


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='recent']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        check(rows)
        if k=='fresh':
            assert rows[0]['trace']==raw[0]['trace']
        changed = False
        for a,b in zip(rows,ref,strict=True):
            assert all(a[f]==b[f] for f in ('seed','level','warm','framing','angle','release_z'))
            if changed:
                continue
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert t['blend'] is not None and u['field'] is not None
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


if __name__=='__main__':
    assert run.fit()==json.loads(BANK.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),Path(earlier.__file__),
             ROOT/'PROTOCOL.md',BANK,*[run.path(g) for g in range(4)]}
    earlier.report(run,ROLES,verify,files,dict(recent=run.prior,carry=run.prior.prior),'blend')
