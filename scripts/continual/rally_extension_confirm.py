"""CL1974. Compare public controllers at every historical CL1102 follow-up."""
from pathlib import Path
import sys

import numpy as np

from . import rally_extension_capture as capture, rally_canopy_pilot as practice
from . import rally_rebuild_score as prior
from .rally_extension_capture import ROOT, player, read, store, pins, cpu, source
from .rally_extension_court import court, fixed, PRACTICE

OUT = ROOT/'confirm.json.gz'
ROLES = ('base', 'primary', 'smooth', 'matched', 'wide', 'ball')


def cases(files):
    a = read(capture.IMAGES)
    assert pins(a['pins']) == a['pins']
    files.update([capture.IMAGES, *map(Path, a['pins'])])
    with np.load(capture.STATES) as z:
        states = {tuple(idx):dict(zip(z.files, values, strict=True))
                  for idx, values in zip(z['index'], zip(*map(z.get, z.files), strict=True), strict=True)}
    history = capture.games()
    ids = {p['card']['id'] for g in history for p in g['points']}
    for path in (PRACTICE, source.HISTORY[914]):
        files.add(path)
        assert ids.isdisjoint(p['card']['id'] for g in read(path)['games'] for p in g['points'])
    for i, (g, log) in enumerate(zip(history, a['records'], strict=True)):
        assert i == log['i']
        p, = g['points']
        lens = dict(log['views'])
        for j, request in enumerate(g['requests'][1:], 1):
            t = request['tick']
            start = g['requests'][j-1]['recovery']+4
            obs = p['obs']
            credit = next(k for k in range(start, t+1) if obs[k][0])
            first = next(k for k in range(credit, t+1) if obs[k][1] and obs[k][1][4] < -.85)
            assert credit > start+4
            m = dict(panel=1102, uid=p['card']['id'], i=i, j=j, t=t,
                     credit=credit, first=first, f=request['choice']['f'], revision=request['revision'],
                     won=p['placements']['delivered'][j]['near_landed'])
            image = dict(ball=[o[1] for o in obs[start:start+5]],
                         blade=[lens.pop(k, None) for k in range(start, start+3)]+[None]*2)
            begin, end = states.pop((i, j, 0)), states.pop((i, j, 1))
            assert not end['latch'] and not end['received']
            yield m, p, start, image, begin, end
        assert not lens
    assert not states


def models(files):
    files.update({Path(__file__), Path(practice.__file__), Path(practice.early.__file__),
                  Path(practice.player.__file__), Path(practice.player.lens.__file__),
                  Path(prior.__file__), Path(prior.ordinary.__file__), *source.TRAIN, PRACTICE, practice.early.IMAGES})
    train = read(PRACTICE)['games']
    cameras = read(practice.early.IMAGES)['games']
    early = practice.early.make(cameras, train, None)[1]
    ready = practice.player.ready_posture(train)
    return player.load(files), early, ready, (*source.bank(), None)


def prepare(m, p, start, img, models, limits):
    high, predictions, ready, bank = models
    t = m['t']
    np.testing.assert_array_equal(p['obs'][t][3][:5], ready)
    f = np.array(m['f'])
    ordinary = prior.replay(bank, f, m['revision'], ready, limits)
    before = np.asarray(p['actions'][start:t])[:, :5]
    n = min(len(p['actions'])-t, 46)
    if hit := p['placements']['delivered'][m['j']]['near_contact']:
        n = min(n, hit['step']-t)
    np.testing.assert_array_equal(ordinary[:n], np.array(p['actions'][t:t+n])[:, :5])
    hints = {k:practice.player.predict(v, img, k == 'rgb') for k, v in predictions.items()}
    details = {k:v.tolist() if v is not None else None for k, v in hints.items()}
    prefix, actors = dict(base=before), {}
    for name in ROLES[1:]:
        hint = hints['ball' if name == 'ball' else 'rgb']
        if not player.use(hint):
            continue
        q = start+4
        ref = np.array(p['obs'][q][3][:5])
        style = name if name in ('smooth', 'matched') else 'reset'
        actor = player.High(high, ready, ref, before[3], limits, hint, style=style, wide=name == 'wide')
        prep = [actor.prepare(o[0], o[1]) for o in p['obs'][q:t]]
        prefix[name] = np.vstack([before[:4], prep])
        details[name] = actor.cue(f)
        actors[name] = actor
    return ordinary, prefix, actors, details


class Record:
    def __init__(self, actor, obs, ordinary):
        self.actor, self.obs, self.ordinary = actor, obs, ordinary
        self.references = []

    def __call__(self, k, q, ref):
        if k >= len(self.ordinary):
            return np.zeros(5)
        self.references.append(ref.tolist())
        packet = self.obs[k][1] if k < len(self.obs) else None
        return self.actor.command(packet, self.ordinary[k], q, ref)


def evaluate(env, m, p, start, img, begin, end, weights):
    ordinary, prefix, actors, note = prepare(m, p, start, img, weights, env.limits)
    groups = {}
    for name, actions in prefix.items():
        groups.setdefault(actions.tobytes(), []).append(name)
    branches, index = [], {}
    for labels in groups.values():
        commands = prefix[labels[0]]
        state, reason, history = env.advance(begin, end, commands)
        if reason:
            for label in labels:
                index[label] = len(branches)
                branches.append(dict(reason=reason, history=np.asarray(history).tolist(),
                                     tape=np.vstack([commands, np.zeros_like(ordinary)]).tolist(), grades=[]))
            continue
        runners = {}
        for label in labels:
            if label == 'base':
                runners[label] = fixed(ordinary)
            else:
                np.testing.assert_allclose(state['ref'][:5], actors[label].arm.ref, atol=1.e-9, rtol=0.)
                runners[label] = Record(actors[label], p['obs'][m['t']:m['t']+46], ordinary)
        outcomes = env.run(state, runners)
        for label, b in outcomes.items():
            index[label] = len(branches)
            path = np.vstack([commands, b['tape']])
            b.update(reason=None, history=np.array(history).tolist(), tape=path.tolist())
            if label != 'base':
                b.update(references=runners[label].references, revision=actors[label].revision)
                g = b['grades'][0]
                if b['revision'] is not None and g['hit']:
                    assert b['revision'] < g['approach'][0]*60.
            branches.append(b)
    assert index['base'] == 0
    original = branches[0]
    np.testing.assert_allclose(original['history'], [o[2][:5] for o in p['obs'][start:m['t']+1]],
                               atol=1.e-7, rtol=0.)
    assert original['grades'][0]['win'] == m['won']
    assert original['grades'][0]['hit'] == (p['placements']['delivered'][m['j']]['near_contact'] is not None)
    return dict(m=m, start=start, details=note, branches=branches,
                index={name:index.get(name, 0) for name in ROLES})


def run():
    files = capture.required()
    weights = models(files)
    assert not OUT.exists()
    rows = []
    with court(files) as env:
        for m, p, start, img, begin, end in cases(files):
            row = evaluate(env, m, p, start, img, begin, end, weights)
            rows.append(row)
            if not m['won'] or len(rows)%10 == 0 or any(not b['grades'] or not b['grades'][0]['win']
                                                       for b in row['branches']):
                practice.pilot.review(row)
        assert len(rows) == sum(len(g['requests'])-1 for g in capture.games())
        store(OUT, files, rows=rows, checks=env.checks, limits=env.limits.tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(7000)
    run()
