"""CL1790. Reconstruct launches independently and check optical versus timing credit."""
import json
from pathlib import Path
import sys

import numpy as np

from . import fresh_effort as job, fresh_effort_score as score
from .fresh_effort import ROOT, read, pins


def run():
    from scripts.experimental import tt462_streak_witness as oracle
    start = job.cpu()
    results = json.loads(score.RESULT.read_bytes())
    assert all(job.digest(k)==v for k,v in results['pins'].items())
    deck = json.loads(job.DECK.read_bytes())['deck']
    files = {Path(__file__),Path(oracle.__file__),job.DECK,score.RESULT}
    table = {}
    for role in job.ROLES:
        ids = []
        playable = []
        commands = 0
        for i in range(24):
            g = read(job.path(role,i))['game']
            for j,p in enumerate(g['points']):
                c,s = oracle.required_serve(deck,i,j)
                assert c==p['card'] and np.array_equal(s,p['shot'])
                ids.append(c['id'])
                if p['offers']:
                    playable.append(c['id'])
                commands += len(p['actions'])
        table[role] = dict(ids=ids,playable=playable,commands=commands)
    timing = {}
    for role in ('update','fixed'):
        x = results['data'][role]['learning']['rows']
        timing[role] = dict(changed=sum(r['estimate']!=r['alternate'] for r in x),
            correct_positive=sum(r['truth'] and r['early'] for r in x),
            truth=sum(r['truth'] for r in x),
            magnitude_mae=float(np.mean([abs(r['estimate']-r['wanted']) for r in x])))
    buf = json.dumps(dict(table=table,timing=timing,cpu=job.cpu()-start,pins=pins(files)),allow_nan=False)
    with (ROOT/'launches.json').open('x') as f:
        f.write(buf+'\n')
    print(timing)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    run()
