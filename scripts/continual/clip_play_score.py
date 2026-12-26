"""CL1251. Reproduce the initial clip and successive public response estimates."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import numpy as np
from . import clip_play as run,changed_ball_score as prior
from .clip_play import ROLES,ROOT
from .body_cross_score import original,linear,paired,sim,earlier,blend


def source(g):
    rows = json.loads(run.clip_transfer.CLIPS.read_text())['rows']
    r = next(r for r in rows if r['g']==(1,2,4,5)[g] and not r['j'])
    y = r['result']
    v = np.sqrt(y['observed']/y['drop'])
    assert abs(v-json.loads(run.SOURCE.read_text())['clips'][g])<1.e-12
    return float(v)


audit = prior.audit


def check(history,g,role):
    name = history[0]['role']
    seed = run.clip_transfer.PRIOR if name=='online' else source(g)
    with patch.object(prior.old,'restore',lambda *_:seed):
        return audit(history,g,'shared' if name=='clip' else 'recall')


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),patch.object(prior,'audit',check),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='reference']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        check(rows,g,'shared')
        blend.check([dict(r,role='fresh') for r in rows])
        assert not any(t['started'] for t in rows[-1]['trace'])
        if k=='online':
            assert rows[0]['trace']==ref[0]['trace']
        if k=='clip':
            assert rows[0]['trace']==raw[0]['trace']
        changed = False
        for a,b in zip(rows,ref,strict=True):
            assert all(a[f]==b[f] for f in ('seed','offer','level','angle','release_z','framing','warm'))
            if changed:
                continue
            assert a['prefix']==b['prefix']
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert a['optical_prior']!=b['optical_prior']
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


def main():
    files = {Path(__file__),Path(run.__file__),Path(prior.__file__),ROOT/'PROTOCOL.md',run.SOURCE,
             *map(Path,json.loads(run.SOURCE.read_text())['pins']),*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,dict(reference=run.prior),'blend')


if __name__=='__main__':
    main()
