"""Post hoc support gate on the TT1870 paired archive."""
from pathlib import Path
import numpy as np
from . import tt1871_wing_support as W
from .tt4_transfer_trial import _read,_write,_hash

M = W.M
ROOT = Path('artifacts/tt1872_lag_gate')


def run():
    paths = [Path(__file__),Path(W.__file__),M.PLAN,M.BANK,M.ROOT/'summary.json']
    source = {}
    for n in [1430,1540,1600,1607,1654,1706]:
        f, = ROOT.parent.glob(f'tt{n}_*/summary.json')
        paths.append(f)
        source.update({r['prefix']:r for r in _read(f)['rows']})
    with np.load(M.BANK) as data:
        bank = [data[k] for k in ('key','q','lag','velocity')]
    rows = []
    for r in _read(M.ROOT/'summary.json')['rows']:
        t = source[r['prefix']]
        f = Path(t['f'])
        paths.append(f)
        ticks = _read(f)['points'][t['point']]['windows'][t['leg']]['ticks']
        gap = W.distances(M.key(ticks[:7]),bank)
        assert t['paid']==r['legal'][0]
        rows.append(dict(prefix=r['prefix'],gap=gap,legal=r['legal']))
    y = np.array([r['legal'] for r in rows])
    mask = np.array([r['gap'][-1]>1 for r in rows])
    def score(a,use):
        b = np.where(use[:,None],a,a[:,:1])
        return dict(uses=int(use.sum()),legal=b.sum(0).tolist(),saved=(b&~b[:,:1]).sum(0).tolist(),
                    lost=(~b&b[:,:1]).sum(0).tolist())
    stats = dict(earlier=score(y[:46],mask[:46]),later=score(y[46:],mask[46:]))
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        stats=stats,rows=rows,roles=M.ROLES,method='After observing partial overlap, keep prior whenever '
        'TT1871 coverage holds, otherwise use each TT1870 change. Historical exploratory only.'))
    print(stats)


if __name__=='__main__':
    run()
