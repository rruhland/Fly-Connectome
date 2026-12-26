"""CL1561. Chronological read-before-write calibration and native effect scoring."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import packet_calibration as cal, signed_response_archive as archive

ROOT = cal.ROOT
PANELS = {
    486:'cl486_live_revision/online/live-0.json.gz',
    488:'cl488_fresh_revision/online/live-0.json.gz',
    523:'cl523_rolling_mode/rolling/live-0.json.gz',
    909:'cl909_intercept_games/carry/live-3.json.gz',
    914:'cl914_stroke_replication/carry/live-0.json.gz',
    1558:'cl1558_crossing_games/toward/live-1.json.gz',
}


def examples(games):
    for i,g in enumerate(games):
        obs = [v for p in g['points'] for v in p['obs']]
        for j,r in enumerate(g['requests']):
            t = r['tick']
            v = r['revision']
            f = np.array(r['choice']['f'])
            sample = cal.replacement(obs[t+cal.K][1])
            label = v.get('later')
            if label is not None:
                at = v['learned_at']
                assert at>cal.K
                k,actual = cal.cam.measurement([o[1] for o in obs[t:t+at+1]])
                assert k==at
                np.testing.assert_allclose(label,actual,atol=1.e-10,rtol=0.)
            yield i,j,f,v,sample,label


def practice(games):
    fixed = cal.Calibration()
    history = []
    for _,_,_,_,sample,label in examples(games):
        fixed.add(sample,label)
        if sample is not None and label is not None:
            history.append((sample[1],(np.array(label)-sample[0])/cal.SCALE))
    return fixed,history


def gain(pair):
    return float(np.clip(pair[0]/(1.+pair[1]),0.,1.5))


def schedule(games, fixed, original):
    online = deepcopy(fixed)
    history = original.copy()
    cold = cal.Calibration()
    sums = np.zeros(2)
    previous = latest = None
    rows = {}
    for i,j,f,v,sample,label in examples(games):
        if j==0:
            previous,latest = latest,None
        evidence = v['weight']*np.array(v['delta'])
        np.testing.assert_allclose(gain(sums),v['gain'],rtol=0.,atol=1.e-12)
        if v['length']<=4:
            omitted = deepcopy(online)
            remaining = sums.copy()
            if previous is not None:
                value,y,term = previous
                omitted.add(value,y,-1)
                remaining -= term
            old = f+v['gain']*evidence
            pred = dict(rolling=old,unit=f+evidence,initial=f,rolling_omit=f+gain(remaining)*evidence)
            if sample is None:
                pred.update({name:old for name in cal.ROLES if name not in pred})
            else:
                x,y = map(np.asarray,zip(*history))
                shuffled = deepcopy(online)
                shuffled.cross = x.T@np.roll(y,len(y)//2,axis=0)
                pred['raw'] = sample[0]
                for role,m in zip(('fixed','online','cold','rotated','omit'),
                                  (fixed,online,cold,shuffled,omitted),strict=True):
                    pred[role] = m.predict(sample)
            rows[i,j] = dict(label=label,first=not any(k==i for k,l in rows),n=online.n,
                supported=sample is not None,predictions=[pred[name].tolist() for name in cal.ROLES],
                gain=v['gain'],gain_omit=gain(remaining))
        if label is not None:
            x = evidence[:3]/cal.SCALE[:3]
            y = np.subtract(label,f)[:3]/cal.SCALE[:3]
            term = np.array([x@y,x@x])
            sums += term
            latest = sample,label,term
            if sample is not None:
                online.add(sample,label)
                cold.add(sample,label)
                history.append((sample[1],(np.array(label)-sample[0])/cal.SCALE))
    return rows


def schedules(files):
    paths = {panel:archive.DATA/name for panel,name in PANELS.items()}
    files.update(paths.values())
    games = {panel:archive.read(p)['games'] for panel,p in paths.items()}
    ids = lambda gs:{p['card']['id'] for g in gs for p in g['points']}
    prior,history = practice(games[486])
    result = {}
    for panel in list(PANELS)[1:]:
        assert ids(games[486]).isdisjoint(ids(games[panel]))
        result[panel] = schedule(games[panel],prior,history)
    return result,prior.n
