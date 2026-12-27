"""CL1763. Post hoc breakdown of omitted evidence on realized game histories."""
from pathlib import Path
import json

from . import proposal_calibration_score as score
from .proposal_calibration_score import ROOT, parent, first, job, source, policy


def audit(games,trace):
    """Hold observations fixed and compare carrying every label to the actual rollovers."""
    protected = policy.scalar.optical.Gain()
    unlimited = policy.scalar.optical.Gain()
    records = []
    for row,g in zip(trace,games,strict=True):
        boundary = next((d['leg'] for d in row['decisions'] if d['use']),len(g['requests']))
        assert len(g['requests'])==g['returns']+1
        removed = []
        for j,r in enumerate(g['requests'],1):
            old = unlimited.norm
            learned = policy.scalar.learn(unlimited,r)
            if j<=boundary:
                policy.scalar.learn(protected,r)
            elif learned:
                removed.append(dict(leg=j,weight=unlimited.norm-old,fault=j>g['returns']))
        assert protected.read()==row['kept']['estimate']
        records.append(dict(i=row['i'],after=protected.read(),full=unlimited.read(),removed=removed))
    return records


def main():
    old = job.read(parent.PATH)['branches']
    prior = job.read(first.PATH)['branches']
    data = job.read(job.PATH)
    result = json.loads(score.RESULT.read_text())
    assert source.digest(job.PATH)==result['pins'][str(job.PATH)]
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p)
            for p in (job.PATH,score.RESULT,Path(__file__))}
    archive = source.games()
    games = dict(proposal=[],monitor=[])
    for entry in data['rows']:
        i = entry['i']
        if entry['role'] in games:
            pool = job.pool(i,archive[i],old,prior)
            g = {**pool,**data['branches']}[entry['source']]
            games[entry['role']].append(g)
    records = {key:audit(gs,[r for r in result['trace'] if r['role']==key]) for key,gs in games.items()}
    with (ROOT/'use.json').open('x') as f:
        json.dump(dict(roles=records,pins=pins),f,allow_nan=False,indent=2)
        f.write('\n')


if __name__=='__main__':
    main()
