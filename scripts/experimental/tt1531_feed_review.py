"""Regenerate public commands and compare paired first launches."""
from pathlib import Path
from statistics import mean

import numpy as np

from . import tt1530_feed_transfer as S
from .tt4_transfer_trial import _read, _write, _hash


def check(path, k, seed, e, p):
    z = _read(path)
    state = _read(S.A.END)['end']
    state['bounce']['e'] = e
    t, proof = z['trial'], z['proof']
    assert z['protocol'] == _hash(S.PLAN) and z['state'] == state
    assert t['physics'] == p['physics'][k] and t['view'] == 'hybrid' and t['seed'] == seed
    assert proof['gap'] > 0 and proof['trace'] == t['motor']['goals_and_force_sha256']
    assert len(proof['verified']) == t['score']
    assert state['bounce']['trials'] == 0
    model = S.A.X.K.Fixed(np.array(z['limits']), S.W.CENTER, S.W.RISE)
    model.e = e
    contact = next((v for v in t['events'] if v['kind']=='contact'), None)
    before = contact['step'] if contact else t['ticks']
    impulses = []
    for i, (packet, u) in enumerate(zip(z['history'], t['actions'], strict=True)):
        inputs = [None if v is None else np.array(v) for v in packet]
        assert model.step(*inputs).tolist() == u
        if i < before and model.last:
            down, aim = model.last[-2:]
            impulses.append(float(np.clip((aim-e*down)/(1+e), -.04, .38)))
    assert model.state() == state['bounce']
    first = next((v for v in t['events'] if v['kind']=='bounce' and v['index']==1), None)
    return z, dict(source=_hash(path), contact_step=before, impulse_mps=impulses,
                   rise_mm=1000*first['rise'] if first else None,
                   error_mm=1000*abs(first['rise']-p['target']) if first else None)


def analyze():
    p = _read(S.PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    rows, avg = [], {}
    for seed in p['seeds']:
        for k in p['physics']:
            files = [S.ROOT/f'{seed}-{k}-{a}.json.gz' for a in S.ARMS]
            if not all(f.exists() for f in files):
                continue
            a, x = check(files[0], k, seed, p['feed'][k], p)
            b, y = check(files[1], k, seed, p['game'], p)
            assert a['trial']['events'][0] == b['trial']['events'][0]
            n = min(x['contact_step'], y['contact_step'])
            diff = next((i for i, (u, v) in enumerate(zip(a['trial']['actions'][:n],
                        b['trial']['actions'][:n])) if u != v), None)
            stop = n if diff is None else diff+1
            assert a['history'][:stop] == b['history'][:stop]
            rows.append(dict(seed=seed, setting=k, first_action_change=diff, feed=x, game=y))
    for k in p['physics']:
        group = [r for r in rows if r['setting']==k]
        if group and all(r[a]['error_mm'] is not None for r in group for a in S.ARMS):
            avg[k] = {a:mean(r[a]['error_mm'] for r in group) for a in S.ARMS}
    passed = (len(rows)==len(p['seeds'])*len(p['physics']) and avg.keys()==p['physics'].keys()
              and all(v['feed'] <= .9*v['game'] for v in avg.values()))
    return dict(protocol=_hash(S.PLAN), rows=rows, average_mm=avg, passed=passed)


if __name__ == '__main__':
    out = analyze()
    print(out['average_mm'], out['passed'])
    _write(S.ROOT/'summary.json', out)
