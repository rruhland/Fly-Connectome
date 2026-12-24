"""CL967. Check matched image histories and verify both release decisions."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import edge_history as trial, local_contrast_score as audit
from .edge_history import ROOT,sim,replay,panel

METHODS = ('original','history')


def verify(prefix,challenge):
    proof = json.loads((replay.ROOT/'results.json').read_text())
    previous = {v['seed']:v for v in proof['rows'] if v['role']=='broad'}
    observed = {r['seed']:r for g in range(4) for r in sim.play.read(replay.pilot.ROOT/f'part-{g}.json.gz')}
    assert len(previous)==len(prefix)==len(observed)==28
    for r in prefix:
        assert r['proof']==previous[r['seed']]
        first = r['roles']['original']['first']
        end = .3 if first is None else first
        r['frames'] = [p for p in observed[r['seed']]['detections'] if p['gate']['read']<=end]
    prior = sim.play.read(audit.DATA)['fresh']
    assert len(challenge)==len(prior)==120
    for a,b in zip(challenge,prior,strict=True):
        assert all(a[k]==b[k] for k in ('seed','kind','digests','frames','deadline'))
        assert a['roles']['original']==dict(b['roles']['original'],reuse=[])
    with patch.object(audit,'METHODS',METHODS):
        for r in prefix+challenge:
            audit.replay(r)
    for i in panel.SEEDS:
        rows = {r['kind']:r for r in challenge if r['seed']==i}
        assert rows['drop']['roles']==rows[panel.TWIN]['roles']


def grade(prefix,challenge):
    scores = {}
    for arm in ('first','checked'):
        tests = {k:{stage:audit.summary(rows,stage,arm) for stage in METHODS}
                 for k,rows in [('prefix',prefix),('challenge',challenge)]}
        a,b = tests['prefix'].values()
        x,y = tests['challenge'].values()
        new = sorted(set(y['false'])-set(x['false']))
        delayed = [r['seed'] for r in prefix if r['roles']['original'][arm] is not None and
                   (r['roles']['history'][arm] is None or r['roles']['history'][arm]>r['roles']['original'][arm])]
        extra = sorted(set(b['timely'])-set(a['timely']))
        passed = len(extra)>=2 and not (delayed or new or b['false'] or b['premature'] or y['premature'])
        scores[arm] = dict(tests,extra=extra,new=new,delayed=delayed,passed=passed)
    return scores


def main():
    start = process_time()
    paths = [ROOT/f'{k}.json.gz' for k in ('prefix','challenge')]
    prefix,challenge = [sim.play.read(p) for p in paths]
    a,b = prefix['rows'],challenge['rows']
    verify(a,b)
    scores = grade(a,b)
    files = {*paths,ROOT/'PROTOCOL.md',replay.ROOT/'results.json',audit.DATA,Path(__file__),
             *[Path(p.__file__) for p in (trial,audit,replay,panel,trial.observer,trial.observer.release_identity)]}
    pins = {str(p.resolve().relative_to(Path.cwd())):replay.score.base.digest(p) for p in files}
    data = dict(scores=scores,cpu=prefix['cpu']+challenge['cpu']+process_time()-start,pins=pins)
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    for k,v in scores.items():
        print(k,v['extra'],v['new'],v['delayed'],v['passed'])
        for name,row in v['challenge'].items():
            print(name,[len(row[s]) for s in ('timely','false','premature','twins')])
    print(data['cpu'])


if __name__=='__main__':
    main()
