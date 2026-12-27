"""CL1751. Prequential replacement decisions on recorded public forecasts."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import track_age as learner, pace_games_deck
from .track_age import ROOT, K

SOURCE = pace_games_deck.ROOT/'original/live-1.json.gz'
ROLES = ('ordinary','early','omit','reset','rotate','raw')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def games():
    with gzip.open(SOURCE) as f:
        return json.load(f)['games']


def schedule(roster):
    early = learner.Competition()
    omit = learner.Competition()
    gain = learner.revise.Gain()
    for i,g in enumerate(roster):
        reset = learner.Competition()
        cursor = 0
        requests = iter(g['requests'])
        for p in g['points']:
            camera = [o[1] for o in p['obs']]
            for j in range(p['offers']):
                r = next(requests)
                rev = r['revision']
                t = r['tick']-cursor
                length = rev['length']
                f = np.asarray(r['choice']['f'])
                assert gain.read()==rev['gain']
                label = rev.get('later')
                if label is not None:
                    at = rev['learned_at']
                    assert at>K
                    check,actual = learner.cal.cam.measurement(camera[t:t+at+1])
                    assert check==at and np.array_equal(actual,label)
                if j:
                    present = camera[:t+K+1]
                    assert len(present)==t+K+1
                    pair,shift = learner.window(present,length,f,gain.read())
                    usable = pair is not None and label is not None
                    row = dict(i=i,uid=p['card']['id'],leg=j+1,t=t+cursor,age=length,
                               earlier=shift,observed=label is not None,available=pair is not None)
                    if pair is not None:
                        if not shift:
                            decision = dict(early=early.predict(pair),omit=omit.predict(pair),
                                            rotate=early.predict(pair,True),reset=reset.predict(pair))
                            decision.update(ordinary=dict(use=False),raw=dict(use=True))
                            row['decisions'] = decision
                            evidence = rev['weight']*np.asarray(rev['delta'])
                            assert np.array_equal(pair[0],f+rev['gain']*evidence)
                        if usable:
                            target = learner.shifted(label,shift)
                            row.update(credit=learner.credit(pair,target),
                                       errors=learner.errors(pair,target).tolist())
                    yield row
                    if usable:
                        early.add(pair,target)
                        reset.add(pair,target)
                        if not shift:
                            omit.add(pair,target)
                if label is not None:
                    gain.update(rev['weight']*np.asarray(rev['delta']),np.subtract(label,f))
            cursor += len(camera)
        assert next(requests,None) is None and g['complete']


def evaluate(rows):
    short = [r for r in rows if not r['earlier']]
    long = [r for r in rows if r['earlier']]
    pairs = [r for r in short if r['observed'] and r['available']]
    assert pairs
    def err(r,role):
        return r['errors'][int(r['decisions'][role]['use'])]
    def one(role):
        error = [err(r,role) for r in pairs]
        diffs = {}
        for other in ('ordinary','omit'):
            gains = {}
            disagreements = set()
            for r,v in zip(pairs,error,strict=True):
                gains[r['i']] = gains.get(r['i'],0.)+err(r,other)-v
                if r['decisions'][role]['use']!=r['decisions'][other]['use']:
                    disagreements.add(r['i'])
            diffs[other] = dict(net=sum(gains.values()),without_best=sum(gains.values())-max(gains.values()),
                                differing_starts=len(disagreements))
        return dict(first=error[0],first_five=float(np.mean(error[:5])),mae=float(np.mean(error)),
                    raw=sum(r['decisions'][role]['use'] for r in pairs),
                    credit_mae=float(np.mean([abs(r['credit']-r['decisions'][role].get('forecast',0.))
                                               for r in pairs])),vs=diffs)
    scores = {role:one(role) for role in ROLES}
    a = scores['early']
    passed = (a['mae']<=.9*scores['ordinary']['mae'] and a['mae']<scores['omit']['mae']
              and a['vs']['ordinary']['without_best']>0 and a['vs']['omit']['differing_starts']>=2)
    return dict(advance=passed,short=len(short),long=len(long),covered=len(pairs),
                early_lessons=sum('credit' in r for r in long),scores=scores)


def main():
    protocol = ROOT/'PROTOCOL.md'
    assert digest(protocol)==learner.LOCK
    rows = list(schedule(games()))
    result = evaluate(rows)
    files = [SOURCE,protocol,Path(__file__),Path(learner.__file__),Path(learner.revise.__file__),
             Path(learner.cal.__file__), Path(learner.cal.cam.__file__),Path(__file__).with_name('packet_duel.py')]
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    with (ROOT/'screen.json').open('x') as f:
        json.dump(dict(result,rows=rows,pins=pins),f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    print(json.dumps(result,indent=2))
    print(process_time())


if __name__=='__main__':
    main()
