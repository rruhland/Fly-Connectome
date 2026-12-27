"""CL1751. Use the same long tracks and vary the time of teaching."""
import json

import numpy as np

from . import track_age_native as run
from .track_age_native import learner, ROOT, screen


def lessons(games):
    by_age = learner.Competition()
    by_cue = learner.Competition()
    shortcuts = []
    paired = 0
    for example in screen.schedule(games):
        game = games[example['i']]
        t = example['t']
        v = next(r for r in game['requests'] if r['tick']==t)
        rv = v['revision']
        camera = [o[1] for p in game['points'] for o in p['obs']][:t+learner.K+1]
        current = np.asarray(v['choice']['f'])
        pair,offset = learner.window(camera,rv['length'],current,rv['gain'])
        if pair is None:
            continue
        if not offset:
            controls = example['decisions']
            controls.update(by_age=by_age.predict(pair),by_cue=by_cue.predict(pair))
            assert controls['by_age']['n']==controls['by_cue']['n']
            shortcuts.append(dict(uid=example['uid'],leg=example['leg'],errors=example.get('errors'),
                                  decisions=controls))
        if 'later' not in rv:
            continue
        if offset:
            optical = learner.cal.replacement(camera[-5])
            if optical is None:
                continue
            raw = optical[0].copy()
            raw[2] -= learner.K/60
            contrast,_ = learner.window(camera,learner.K,raw,rv['gain'])
            if contrast is None:
                continue
            paired += 1
        else:
            contrast = pair
        by_age.add(pair,learner.shifted(rv['later'],offset))
        by_cue.add(contrast,rv['later'])
    return shortcuts,paired


def main():
    src = ROOT/'results.json'
    outcomes = json.loads(src.read_text())
    data = run.read(run.PATH)
    games = screen.games()[:outcomes['n']]
    for r in data['rows']:
        if r['role']=='early' and r['i']<len(games) and r['source']!='ordinary':
            games[r['i']] = data['branches'][r['source']]
    # On a reused game the action tape can agree even if its archived optical
    # gain came from the ordinary player's different history. Refit in order.
    gain = learner.revise.Gain()
    for i,g in enumerate(games):
        for r in g['requests']:
            v = r['revision']
            if f'{i}-early' in data['branches']:
                assert v['gain']==gain.read()
            v['gain'] = gain.read()
            if 'later' in v:
                gain.update(v['weight']*np.asarray(v['delta']),np.subtract(v['later'],r['choice']['f']))
    rows,n = lessons(games)
    for r,d in zip(rows,outcomes['checks']['early']['decisions'],strict=True):
        assert (r['uid'],r['leg'])==(d['uid'],d['leg'])
        assert r['decisions']['early']['use']==d['use'] and r['errors']==d['errors']
    scores = {}
    for name in rows[0]['decisions']:
        errors = [row['errors'][int(row['decisions'][name]['use'])] for row in rows if row['errors'] is not None]
        selected = [[row['uid'],row['leg']] for row in rows if row['decisions'][name]['use']]
        scores[name] = dict(mae=float(np.mean(errors)),selected=selected)
        print(name,scores[name])
    print(n,len(rows),run.cpu())
    files = [src,run.PATH,ROOT/'AGE.md']
    result = dict(paired=n,scores=scores,rows=rows,pins={str(f):screen.digest(f) for f in files})
    with (ROOT/'lesson.json').open('x') as f:
        json.dump(result,f,allow_nan=False,separators=(',',':'))
        f.write('\n')


if __name__=='__main__':
    main()
