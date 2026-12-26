"""CL1262. Rebuild the residual with dense regression from completed sensor reads."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch

import numpy as np
from . import edge_play_score as baseline,follow_edge as run,pose_forecast_score as teacher
from .follow_edge import ROLES,ROOT
from .edge_play_score import original,linear,paired,sim,earlier,prior,base,STEP

FIT = teacher.ROOT/'fit.json'


def check(rows):
    weights = np.array(json.loads(FIT.read_text())['weights'])
    k = rows[0]['role']
    learner = teacher.model.Stream(weights)
    report = []
    for r in rows:
        origin = np.array(r['prefix']['origin'][1:4])
        learner.start(origin)
        trace = []
        count = 0
        for t in r['trace']:
            n,f = t['readout'],t['follow']
            assert bool(f)==bool(n and 2<=n['h']<=6)
            q = np.asarray(t['encoder'])
            learner.update(q)
            if f:
                proposed = np.clip(np.array(f['before'])+origin,-34*STEP,34*STEP)
                if t['side']:
                    assert t['side']['before']==f['before']
                else:
                    np.testing.assert_array_equal(t['issued'][1:4],proposed)
                alpha = t['blend']['alpha'] if t['blend'] else 0.
                x,h = teacher.model.features(n,q,learner.old,proposed,learner.last,origin,alpha,t['effect']['n'])
                w = weights if k=='locked' else (learner.cold if k=='cold' else learner.online).weights()
                shift = float(w@x)
                np.testing.assert_allclose(x,f['x'],atol=1.e-9,rtol=0)
                np.testing.assert_allclose([shift,h],[f['shift'],f['base']],atol=1.e-8,rtol=0)
                assert f['seen']==learner.online.n
                learner.pending.append((learner.i+n['h'],x,dict(pred=dict(hold=h))))
                n = dict(n,pending=[n['pending'][0]+shift,*n['pending'][1:]])
                count += 1
            learner.old,learner.last = np.array(t['issued'][1:4]),q
            trace.append(dict(t,readout=n))
        actions = baseline.commands(dict(r,trace=trace))
        assert r['offer']!=8 or not (actions or count)
        report.append(dict(seed=r['seed'],calls=count,learned=learner.online.n,actions=actions))
    return report


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),patch.object(prior,'audit',baseline.audit),
          patch.object(prior.quiet.audit,'blade',base.geometry),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='track']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        baseline.audit(rows,g,'shared')
        check(rows)
        assert not any(t['started'] for t in rows[-1]['trace'])
        for other in ([ref,raw[:9]] if k!='adapt' else [ref]):
            changed = False
            for j,(r,b) in enumerate(zip(rows,other,strict=True)):
                assert r['seed']==125301+g*9+j and r['level']==run.level(g,j)
                assert all(r[f]==b[f] for f in ('seed','offer','level','angle','release_z','framing','warm'))
                if changed:
                    continue
                assert r['prefix']==b['prefix']
                for t,u in zip(r['trace'],b['trace'],strict=True):
                    assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                    if t['issued']!=u['issued']:
                        assert t['side'] and u['side'] and t['side']['before']==u['side']['before']
                        assert t['side']['predicted']!=u['side']['predicted']
                        if k=='locked' and u.get('follow'):
                            assert t['follow']['seen']>0
                        changed = True
                        break
    return (*result[:-1],process_time()-start)


def main():
    src = teacher.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),ROOT/'PROTOCOL.md',src,
             *map(Path,json.loads(src.read_text())['pins']),*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,dict(track=run.prior,balanced=run.prior.prior),'blend')
    dest = ROOT/'results.json'
    d = json.loads(dest.read_text())
    raw = [sim.play.read(run.path(g)) for g in range(4)]
    for k,s in d['statistics'].items():
        group = d['groups'][k]
        s['exits'] = [r['seed'] for r in group if r['end']=='edge' and r['active'][1:3]==[True,True]]
        if k in ROLES:
            s['sessions'] = [check([r for r in history if r['role']==k]) for history in raw]
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
