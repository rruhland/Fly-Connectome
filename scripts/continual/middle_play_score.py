"""CL1227. Matched motor and memory checks on the intermediate challenge."""
from concurrent.futures import ProcessPoolExecutor
from .response_return_score import phases
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import learned_opening_score as last,middle_play as run
from .learned_opening_score import original,linear,sim,panel,base,study,contacts,common,matched_compare,paired
from .middle_play import ROOT,ROLES


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    history = {k:[r for r in rows if r['role']==k] for k in ROLES}
    assert history['guided'][0]['trace']==history['carry'][0]['trace']
    for k,v in history.items():
        for j,r in enumerate(v):
            assert r['offer']==j and r['seed']==122701+9*g+j
            assert r['level']==run.level(g,j)
        if k=='guided':
            assert not any('early' in (t['readout'] or {}) for r in v for t in r['trace'])
        else:
            last.replay(v)
    # Up to the first difference in action only the opening request may vary.
    for r,s in zip(history['carry'],history['guided'],strict=True):
        seen = False
        for x,y in zip(r['trace'],s['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            seen |= 'early' in (x['readout'] or {})
            if x['issued']!=y['issued']:
                assert seen and r['offer']>0
                break
        else:
            continue
        break
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = ROOT.parent/'cl1219_response_return/results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',src,
             *map(Path,json.loads(src.read_text())['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    with patch.object(study.panel.run,'LEVEL',(.66,.76)):
        scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = contacts(rows)
        s['phases'] = phases(groups[k])
        s['paired_reads'] = sum('early' in (t['readout'] or {}) for r in rows for t in r['trace'])
        if k!='guided':
            s['memory'] = [v for g in range(4) for v in last.replay(rows[g*8:g*8+8])]
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        print(k,s['all'])
    v = matched_compare('carry',groups,waits,traces,scores)
    for k,c in v.items():
        c['common'] = {j:common(scores['carry']['contacts'][j]['detail'],scores[k]['contacts'][j]['detail'])
                       for j in (2,3,4)}
    d.update(statistics=scores,contrasts=dict(carry=v),
             passed={k:all(c['checks'].values()) for k,c in v.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
