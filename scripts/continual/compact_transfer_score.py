"""CL1238. Check compact timing adaptation and actual motion on new histories."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import compact_transfer as run,cue_play_score as replay,revision_audit as audit
from .compact_transfer import ROLES,ROOT
from .cue_play_score import original,linear,paired,sim,earlier,blend,teacher


def check(rows):
    k = rows[0]['role']
    blend.check([dict(r,role='fresh') for r in rows])
    if k=='reference':
        assert not any('timed' in (t['readout'] or {}) for r in rows for t in r['trace'])
        return
    fit = audit.Fit(json.loads(teacher.FIT.read_text())['optical'],'retained' if k=='compact' else 'continual')
    count = 0
    for r in rows:
        updates = {v['at']:v for v in teacher.lessons(r)}
        starts = {j:(n,x) for j,n,x in teacher.forecasts(r)}
        corrections = {}
        for j,t in enumerate(r['trace']):
            e,n = t['effect'],t['readout']
            assert (t['example'] is not None)==(j in starts)
            if j in starts:
                index,x = starts[j]
                entry = t['example']
                np.testing.assert_allclose(entry['x'],x,rtol=0,atol=1.e-10)
                ms = fit.predict(x)
                assert abs(entry['ms']-ms)<1.e-7 and count==entry['seen']
                assert entry['expected']==e['cue']['time']
                corrections[index] = ms
            if n:
                enabled = e['n']>=2 and bool(e['cue'])
                assert enabled==('timed' in n)
                if enabled:
                    assert not t['blend']
                    assert abs(n['timed']-max(.1,n['h']+.03*corrections[e['n']]))<1.e-8
                    previous = np.array(r['trace'][j-1]['issued'][1:4])/linear.STEP
                    origin = np.array(r['prefix']['origin'][1:4])/linear.STEP
                    desired = previous+np.asarray(n['change'])/linear.STEP
                    lo = np.maximum(np.maximum(-34,origin-34),previous-8)
                    hi = np.minimum(np.minimum(34,origin+34),previous+8)
                    observed = np.array(t['issued'][1:4])/linear.STEP
                    np.testing.assert_array_equal(observed,np.clip(np.floor(desired+.5),lo,hi))
            assert (t['revision'] is not None)==(j in updates)
            if j in updates:
                v = updates[j]
                assert abs(t['revision']-v['y'])<1.e-8
                fit.observe(v['x'],v['y'])
                count += int(k!='compact')


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=replay.shifted,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in raw if r['role']=='compact']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        check(rows)
        changed = False
        for j,(a,b) in enumerate(zip(rows,ref,strict=True)):
            assert a['seed']==123801+g*9+j and a['level']==run.level(g,j)
            assert all(a[f]==b[f] for f in ('seed','level','warm','framing','angle','release_z'))
            if changed or k in ('compact','startup'):
                continue
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert 'timed' in u['readout']
                    if k=='updating':
                        assert abs(u['readout']['timed']-t['readout']['timed'])>1.e-10
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


def main():
    src = audit.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins']),*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,{},'example')


if __name__=='__main__':
    main()
