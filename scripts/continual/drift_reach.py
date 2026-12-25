"""CL1097. Conditional repeated strikes on the tilted drift test."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch

from . import cycle_reach as base,drifting_desk as panel
from .position_response import digest

ROOT = Path('artifacts/cl1097_drift_reach')


@contextmanager
def setup(g):
    # CL1090 expects a single role named early. Only change the record key.
    play = base.sim.play
    read = play.read
    def history(path):
        rows = read(path)
        if path==panel.path(g):
            return [dict(r,role='early') for r in rows if r['role']=='carry']
        return rows
    with (panel.setup(),patch.object(play,'read',history),
          patch.multiple(base,run=panel,trial=panel)):
        yield


def probe(g):
    with setup(g):
        return base.probe(g)


def group(r):
    if 'at' not in r:
        return 'denied'
    if not base.events(r['reference'])[0]:
        return 'weak'
    return 'edge' if len(r['reference'])==2 else 'low'


def grade(rows,n):
    def summarize(sub):
        live = [r for r in sub if 'at' in r]
        return dict(n=len(sub),starts=len(live),
                    actual=[sum(base.events(r['reference'])[i] for r in sub) for i in range(4)],
                    possible=[sum(bool(r['choices'][i]) for r in live) for i in range(4)],
                    touches=sum(any(len(h)>=3 and base.events(h)[0] for h in r['verified'].values())
                                for r in live),
                    common=[max(sum(j in r['choices'][i] for r in live) for j in range(n)) for i in range(4)])
    return dict(all=summarize(rows),by_group=[summarize([r for r in rows if r['g']==g]) for g in range(4)],
                split={k:summarize([r for r in rows if group(r)==k]) for k in ('denied','weak','low','edge')})


def main():
    t = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    for root in (base.ROOT,panel.ROOT):
        p = root/'results.json'
        files.update([p,*map(Path,json.loads(p.read_text())['pins'])])
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(groups,[])
    labels = base.patterns()[1]
    stats = grade(rows,len(labels))
    d = dict(stats,patterns=labels,rows=rows,cpu=sum(cpu)+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,d['cpu'])


if __name__=='__main__':
    main()
