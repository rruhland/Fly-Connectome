"""Reissue all TT1290 streaks and check both players on the common assignments."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import tt1290_oblique_streaks as F
from .tt4_transfer_trial import _hash, _read, _write

T,W = F.T,F.W
ROOT = Path('artifacts/tt1291_oblique_witness')


@contextmanager
def course():
    with F.course(),patch.object(W,'ROOT',ROOT):
        yield


def compare(results):
    new,old = (results[k]['games'] for k in ('oblique','common134'))
    for a,b in zip(new,old):
        assert a['assignment']==b['assignment'] and a['opening']==b['opening']
    n = min(len(new),len(old))
    paired = {}
    for role,result in results.items():
        scores = result['scores'][:n]
        rows = result['games'][:n]
        paired[role] = dict(scores=scores,total=sum(scores),median=median(scores),
            zeros=scores.count(0),answered=sum(r['answered'] for r in rows))
    a,b = paired['oblique'],paired['common134']
    advance = (a['median']>b['median'] and a['total']>b['total'] and
               a['zeros']<=b['zeros'] and not results['oblique']['stopped'])
    return dict(n=n,paired=paired,advance=advance)


def replay():
    with course():
        t = process_time()
        W.run(T.VIEWS)
        _write(ROOT/'replay.json',dict(script=_hash(Path(__file__)),protocol=_hash(T.PLAN),
                 cpu=process_time()-t))


def report():
    with course():
        starts = [F.ROOT/f'{role}-start.json' for role in T.VIEWS]
        assert _read(starts[0])==_read(starts[1])
        results = {role:W.summarize(role) for role in T.VIEWS}
        cpu = {role:sum(g['cpu'] for g in T.completed(role)) for role in T.VIEWS}
        data = _read(ROOT/'replay.json')
        assert data['protocol']==_hash(F.PLAN) and data['script']==_hash(Path(__file__))
        cpu['replay'] = data['cpu']
        files = [*starts,ROOT/'replay.json',F.PLAN,Path(__file__),Path(W.__file__)]
        pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
        comparison = compare(results)
        _write(ROOT/'summary.json',dict(protocol=_hash(F.PLAN),pins=pins,results=results,
            cpu=cpu,comparison=comparison))
        print(comparison,cpu,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('actions',nargs='+',choices=('replay','report'))
    for action in parser.parse_args().actions:
        globals()[action]()
