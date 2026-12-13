"""Test a relative decision rule on prior records and a complete matched trajectory."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2282_selector_floor as history
from .tt4_transfer_trial import _read,_write,_hash

F,A = history.F,history.A
ROOT = Path('artifacts/tt2283_relative_choice')
PLAN = ROOT/'protocol.json'


class Relative(F.Credit):
    """TT2054 two-action online choice using only the estimated advantage."""
    def choose(self,q):
        assert self.mode in ('online','frozen','cold') and len(self.base)==2
        return history.relative(self.predict(q)),1


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (history,F,A,F.Q.S,F.Q.G)]
    files += [Path(__file__),F.BANK,F.Q.S.DATA,history.ROOT/'summary.json',
              A.ROOT/'summary.json',A.ROOT/'frozen/replay/fixed.json']
    files += sorted((A.ROOT/'frozen').glob('fixed-??.json.gz'))
    _write(PLAN,dict(pins=F.W.T.G.B.A.pins(files),method='Post hoc after observing 4921. '
        'Keep 0.05 comparative margin, remove absolute 0.35 threshold. '
        'Compare sequential decisions on 142 historical approaches where '
        'ordinary and TT2051 outcomes are both available. Only observe actual '
        'chosen feedback each time. On the TT2280 frozen trajectory use this '
        'online replacement to reissue every selector decision, stopping on '
        'any mismatch. If all match, report known scores of this same path. '
        'TT2054 selector memory is separate from ordinary motor state. '
        'No new native run or new credited streaks.',
        gate='Consider new live comparison only after two net gains on 142 '
        'without regression on any of the three chronological blocks.'))


def transfer():
    rows,x,y,n = F.Q.G.load()
    with np.load(F.BANK) as b,np.load(F.Q.S.DATA) as f:
        np.testing.assert_array_equal(b['x'],x[133:n])
        pay = np.column_stack([y[n:,0],f['legal'][:,3]]).astype(bool)
        models = {k:cls(b['x'],b['y'],mode) for k,cls,mode in [
            ('original',F.Credit,'online'),('relative',Relative,'online'),
            ('original_frozen',F.Credit,'frozen'),('relative_frozen',Relative,'frozen')]}
    result = {}
    for k,actor in models.items():
        rewards,actions = [],[]
        for q,r in zip(x[n:],pay,strict=True):
            a,_ = actor.choose(q)
            actions.append(a)
            rewards.append(bool(r[a]))
            actor.feedback(q,a,bool(r[a]))
        result[k] = dict(actions=actions,rewards=rewards,total=sum(rewards),
            blocks=[sum(rewards[:87]),sum(rewards[87:111]),sum(rewards[111:])])
    return result


def reissue():
    summary = _read(A.ROOT/'summary.json')
    frozen = summary['panels']['frozen']
    with np.load(F.BANK) as b:
        actor = Relative(b['x'],b['y'],'online')
    decisions = []
    scores = []
    for f in sorted((A.ROOT/'frozen').glob('fixed-??.json.gz')):
        assert _hash(f)==summary['pins'][str(f)]
        game = _read(f)
        for pt in game['points']:
            for k,c in enumerate(pt['credit']):
                e = c['eligibility'] or {}
                if 'estimate' not in e:
                    continue
                q = F.W.key([pt['windows'][k]['ticks'][0]],None,0)
                np.testing.assert_array_equal(q,e['estimate'])
                a,_ = actor.choose(q)
                if a!=e['program']:
                    return dict(matched=False,completed=scores,decisions=decisions)
                decisions.append(dict(launch=pt['card']['id'],leg=k,action=a,
                                       value=actor.predict(q).tolist(),legal=c['legal']))
                actor.feedback(q,a,c['legal'])
        scores.append(game['returns'])
    assert scores==frozen['summary']['stats']['scores']
    assert len(decisions)==len(actor.memory)==len(frozen['rows'])
    return dict(matched=True,completed=scores,decisions=decisions)


def report():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    result = transfer()
    before,after = result['original'],result['relative']
    passed = (after['total']>=before['total']+2 and
              all(a>=b for a,b in zip(after['blocks'],before['blocks'],strict=True)))
    return dict(plan=_hash(PLAN),transfer=result,matched=reissue(),passed=passed)


if __name__=='__main__':
    if not PLAN.exists():
        design()
    s = report()
    _write(ROOT/'summary.json',s)
    print({k:v['blocks'] for k,v in s['transfer'].items()},s['matched']['matched'],s['passed'])
