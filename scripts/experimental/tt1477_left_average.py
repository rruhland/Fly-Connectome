"""Test the direct mean of prior successful motor histories on complete fast-left games."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import tt1397_block_witness as W, tt1475_context_value as V
from .tt4_transfer_trial import _hash,_read,_write
H,A = W.H,V.A
ROOT = Path('artifacts/tt1477_left_average')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'library.npz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    deck = p['deck']['fingerprints']
    ids = set(map(int,deck))
    hashes = set(deck.values())
    cfg = _read(A.PLAN)
    exclude = ids | {r['launch'] for r in _read(A.M.PLAN)['train'] if r['fingerprint'] in hashes}
    with np.load(A.BANK) as archive:
        keep = ~np.isin(archive['ids'],list(exclude))
        np.savez_compressed(BANK,**{k:archive[k][keep] for k in archive.files})
    files = [Path(m.__file__) for m in (A,H,W,H.T,H.H.S,H.M.D)]
    files += [Path(__file__),H.PLAN,H.ROOT/'prior.json',W.ROOT/'summary.json',A.BANK,A.PLAN,BANK,
              A.M.PLAN,V.PLAN,V.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(fixed=cfg['center'],roles=['fixed'],kept=int(sum(keep)),excluded=sorted(exclude),
        method='Test fixed TT1453 mean on fast left swings in the TT1395 development '
        'games. No TT1475 fitted values. The simple average gained five net on the '
        'left and lost four on the right in TT1475. The eligibility choice is post hoc. '
        'Remove every prior movement with matching deck ID or release hash. '
        'Pre-existing player retains its TT994 memory as in TT1395. Use one '
        'reflected average of twelve earlier successful histories, no teacher, '
        'no subsequent motion change. Only unaffected skills receive new awards. '
        'Same complete panel, partner, independent credit and reissue as TT1397. '
        'Known seven prior activations, all losses. Narrow recovery test only.',
        gate='Beat TT1396 by saving >=3 matched returns, raise total above ten, '
        'no new zeros and >=99% opponent replies. Report TT1397 original threshold separately.')
    _write(PLAN,p)
    print(p['kept'],flush=True)


def average(bank,tick,center):
    d = ((bank['x']-A.key(tick,center))**2).sum(axis=1)
    idx = np.argsort(d,kind='stable')[:A.K]
    mean = np.average(bank['path'][idx],axis=0,weights=1./(.25+d[idx]))
    return A.fold(mean,A.side(tick['x']),center)


class Select(H.T.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.mean_path = None
            if H.M.D.left(x):
                if self.m.recheck is not None:
                    next(self.m.recheck)
                self.mean_path = average(self.bank,dict(x=x,q=q),self.fixed)
        if self.mean_path is None:
            return super().step(j,x,q,prev,ref,limits)
        self.choice = dict(low_block=True,mean_history=True,clock=None,slow=False)
        if j>=20:
            return np.zeros(6)
        stride,lo,hi = [u[:5] for u in limits]
        return np.r_[np.clip((np.clip(self.mean_path[j],lo,hi)-ref[:5])/stride,-.8,.8),0.]


def run(slot):
    with np.load(BANK) as f:
        Select.bank = dict(f)
    with patch.multiple(H,ROOT=ROOT,PLAN=PLAN,Select=Select):
        H.run('fixed',slot)


def verify():
    roles = dict(prior=H,fixed=SimpleNamespace(ROOT=ROOT,PLAN=PLAN))
    with patch.multiple(W,ROOT=ROOT/'replay',ROLES=roles):
        for role in roles:
            W.witness(role)
        W.compare()
    s = _read(ROOT/'replay/summary.json')
    t = s['results']['fixed']
    good = (s['net']>=3 and t['stats']['total']>10 and t['rate']>=.99
            and all(b!=0 or a==0 for a,b in (r['scores'] for r in s['rows'])))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),audit=_hash(ROOT/'replay/summary.json'),
           prior=s['results']['prior']['stats'],stats=t['stats'],net=s['net'],rate=t['rate'],passed=good))
    print(t['stats'],good)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
