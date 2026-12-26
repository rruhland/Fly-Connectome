"""CL1236. Replay causal deadline examples with an independent batch ridge solve."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import cue_play as run,cue_lessons as teacher,response_blend_score as blend
from .cue_play import ROOT,ROLES
from .response_blend_score import original,linear,paired,sim,earlier


def shifted(prefix,origin,taps,h):
    note = prefix[-1]['readout']
    return paired.combined(prefix,origin,taps,note.get('timed',h))


def check(rows):
    role = rows[0]['role']
    model = json.loads(teacher.FIT.read_text())['optical' if role=='compact' else 'motor']
    gram = np.linalg.inv(np.array(model['inverse']))
    target = gram@model['w']
    seen = 0
    blend.check([dict(r,role='fresh') for r in rows])
    for r in rows:
        updates = {v['at']:v for v in teacher.lessons(r)}
        starts = {j:(n,x) for j,n,x in teacher.forecasts(r)}
        corrections = {}
        for j,t in enumerate(r['trace']):
            e,n = t['effect'],t['readout']
            assert (t['example'] is not None)==(j in starts)
            if j in starts:
                index,x = starts[j]
                actual = t['example']
                np.testing.assert_allclose(actual['x'],x,rtol=0,atol=1.e-10)
                assert actual['seen']==seen and actual['expected']==e['cue']['time']
                w = np.linalg.solve(gram,target)
                ms = np.clip(np.dot(w,x[:len(w)]),-65.,65.)
                assert abs(ms-actual['ms'])<1.e-7
                corrections[index] = ms
            if n:
                enabled = e['n']>=2 and bool(e['cue'])
                assert enabled==('timed' in n)
                if enabled:
                    expected = max(.1,n['h']+.03*corrections[e['n']])
                    assert abs(n['timed']-expected)<1.e-8
                    assert not t['blend']
                    prev = np.array(r['trace'][j-1]['issued'][1:4])/linear.STEP
                    origin = np.array(r['prefix']['origin'][1:4])/linear.STEP
                    desired = prev+np.asarray(n['change'])/linear.STEP
                    lo = np.maximum(np.maximum(-34,origin-34),prev-8)
                    hi = np.minimum(np.minimum(34,origin+34),prev+8)
                    observed = np.array(t['issued'][1:4])/linear.STEP
                    np.testing.assert_array_equal(observed,np.clip(np.floor(desired+.5),lo,hi))
            assert (t['revision'] is not None)==(j in updates)
            if j in updates:
                v = updates[j]
                assert abs(t['revision']-v['y'])<1.e-8
                if role=='continual':
                    gram += np.outer(v['x'],v['x'])
                    target += np.asarray(v['x'])*v['y']
                    seen += 1


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=shifted,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='fresh']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        check(rows)
        changed = False
        for a,b in zip(rows,ref,strict=True):
            assert all(a[f]==b[f] for f in ('seed','level','warm','framing','angle','release_z'))
            if changed:
                continue
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert 'timed' in t['readout']
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


if __name__=='__main__':
    src = teacher.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),Path(earlier.__file__),
             ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins']),*[run.path(g) for g in range(4)]}
    refs = dict(fresh=run.prior,recent=run.prior.prior,carry=run.prior.prior.prior)
    earlier.report(run,ROLES,verify,files,refs,'example')
