"""Account separately for target coverage, win retention and sensitivity to one launch."""
from pathlib import Path

import numpy as np

from . import tt1033_stroke_transfer as V
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1034_transfer_limits')


def audit(train,test):
    development = np.zeros((2,2),int)
    for r in train['results']:
        if r['selected'] is None:
            continue
        proposal = np.array(r['legal'])[:,r['selected'],0]
        np.add.at(development,(np.asarray(r['paid'],int),proposal.astype(int)),1)
    transfer = np.zeros((2,2),int)
    net = np.zeros(24,int)
    inactive = np.zeros(2,int)
    for c,y in zip(test['cases'],test['legal'],strict=True):
        if c['paid']!=y[0]:
            continue
        if c['changed']:
            transfer[int(y[0]),int(y[1])] += 1
            net[c['i']] += int(y[1])-int(y[0])
        else:
            assert y[0]==y[1]
            inactive[int(y[0])] += 1
    def project(population,source):
        # Expected net under the original award mix of population if the
        # success and spoilage rates of source had transported unchanged.
        rates = source/source.sum(1,keepdims=True)
        return float(population.sum(1)@np.array([rates[0,1],-rates[1,0]]))
    return dict(training=development.tolist(),transfer=transfer.tolist(),
        inactive=inactive.tolist(),leave_one_game_out=(net.sum()-net).tolist(),
        train_rates_on_held_mix=project(transfer,development),
        held_rates_on_train_mix=project(development,transfer))


def run():
    ROOT.mkdir(exist_ok=True)
    a,b = V.W.ROOT/'summary.json',V.ROOT/'summary.json'
    s = audit(_read(a),_read(b))
    files = [a,b,Path(__file__)]
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
           method='Post hoc breakdown of TT1032 and TT1033 on activated approaches. '
           'Rows index the original award, columns the changed one. Order fault '
           'then legal. Omit each held game in turn. No policy changes.',**s))
    print(s)


if __name__=='__main__':
    run()
