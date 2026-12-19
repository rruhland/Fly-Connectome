"""CL609. Replay matched public transitions against prior baselines."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import local_dynamics as study, bounded_response_score as suite
from .local_dynamics import ROOT


def report():
    with patch.multiple(suite,ROOT=ROOT,bounded=study):
        d = suite.report()
    for f in (Path(__file__),Path(suite.__file__),suite.prior.ROOT/'results.json.gz'):
        d['pins'][str(f.resolve().relative_to(Path.cwd()))] = suite.digest(f)
    g = d['groups']
    def err(panel,k,metric='position'):
        return g[panel][k][metric]
    d['motion'] = (err('pool','all')<=.85*err('pool','follower') and
                   err('pool','all','velocity')<err('pool','follower','velocity') and
                   err('effect','all')<err('effect','follower'))
    def transfer(k):
        return all(v[k]['position']<min(v[a]['position'] for a in ('cold','follower'))
            for v in (d['stats']['pool']['early'],d['stats']['A']['all'],d['stats']['B']['all']))
    d['wrist'] = {k:transfer(k) for k in ('online','frozen')}
    suite._write(ROOT/'results.json.gz',d)
    print(d['motion'],d['wrist'],d['cpu'],d['latency_ns'])
    for k,v in g.items():
        print(k,[(a,round(b['position'],5),round(b['velocity'],5)) for a,b in v.items() if a not in ('linear','velocity')])
    for k,m in [('pool','early'),('A','all'),('B','all')]:
        print(k,[(j,round(r['position']*1000,4)) for j,r in d['stats'][k][m].items()])


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
