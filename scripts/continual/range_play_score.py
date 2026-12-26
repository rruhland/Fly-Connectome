"""CL1183. Check the estimate against the frozen archive before scoring movement."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import ready_span_score as previous,range_play as run
from .range_play import ROLES,fit
from .ready_span_score import sim,prior,opening,base


def verify(g):
    start = process_time()
    result = prior.replay(g,run,ROLES,previous.check)
    raw = sim.play.read(run.path(g))
    before = [r for r in sim.play.read(run.panel.path(g)) if r['role']=='align']
    # CL1182 used CL1175 frame ages. Recompute on the CL1181 images.
    obs = before[0]['x']
    expected = fit.predict(obs['views'],fit.poses(obs['q']))
    assert abs(expected['original']-before[0]['estimate'])<1.e-8
    for k in ROLES:
        history = [r for r in raw if r['role']==k]
        a = history[0]
        assert all(a[f]==before[0][f] for f in ('warm','idle','x','calibration'))
        assert a['prefix']==raw[0]['prefix']
        assert abs(expected['extended']-a['estimate'])<1.e-8
        if k=='anchor':
            assert a['trace']==raw[0]['trace']
        for r,s in zip(history,before,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','warm','angle','level','mode','sign'))
            assert max(map(abs,r['prefix']['origin']))<=18*prior.STEP
            if k=='passive':
                assert not any((t['readout'] or {}).get('falling') for t in r['trace'])
            else:
                opening.verify_commands(r)
    return (*result,process_time()-start)


def main():
    source = fit.ROOT/'results.json'
    files = {source,Path(__file__),*map(Path,json.loads(source.read_text())['pins'])}
    original = base.save
    def save(root,files,result,groups,waits,holds,cpu):
        start = process_time()
        scores = result['statistics']
        for module,roles in ((run,ROLES),(run.panel,('align','wait'))):
            rows = [r for g in range(4) for r in sim.play.read(module.path(g)) if r['level'] is not None]
            for k in roles:
                seen = [r for r in rows if r['role']==k]
                assert len(seen)==32 and [r['seed'] for r in seen]==[r['seed'] for r in groups[k]]
                scores[k]['alignment'] = dict(all=previous.detail(seen),
                    cold=previous.detail([r for r in seen if not r['offer']]),
                    switch=previous.detail([r for r in seen if r['offer'] in (3,6)]))
        for k,c in result['contrasts'].items():
            a,b = (scores[key]['alignment']['cold'] for key in ('range',k))
            if k in ('align','wait'):
                c['checks'].update(cold_tilt=a['tilt']<b['tilt'],cold_contacts=a['second']>b['second'])
            result['passed'][k] = all(c['checks'].values())
        original(root,files,result,groups,waits,holds,cpu+process_time()-start)
    with patch.object(base,'save',save):
        prior.score(run,ROLES,verify,files,run.panel,('align','wait'),'range')


if __name__=='__main__':
    main()
