"""CL1980. Public preparation and incoming packet updates on historical arm starts."""
from pathlib import Path
import sys

import numpy as np

from . import rally_handover as direct, rally_handover_source as source, rally_rebuild_score as prior
from .rally_handover_source import ROOT, PLAN, PRACTICE, CUTS, high, env, read, pins, cpu, store

PILOT = ROOT/'practice.json.gz'
VARIANTS = ('base', 'bridge', 'correct', 'refresh')


class Models:
    def __init__(self, files):
        self.archive = (*prior.source.bank(), None)
        self.games = read(PRACTICE)['games']
        self.images = read(high.early.IMAGES)['games']
        self.home = high.player.ready_posture(self.games)
        self.high = direct.high.load(files)
        self.low = direct.low.history.model(files)
        self.wide = direct.endpoint.model(files)
        self.classic = direct.low.wide.model()
        self.current = False
        files.update([Path(__file__), PLAN, PRACTICE, CUTS, high.early.IMAGES, *prior.source.TRAIN])
        files.update(Path(m.__file__) for m in (direct, prior, prior.ordinary, direct.low, direct.low.wide,
                     direct.low.motor, direct.low.motor.urgent, direct.low.motor.legacy, direct.low.history,
                     direct.endpoint, direct.damper, direct.arrival_clock, direct.kernel, high.early, high.player,
                     high.player.lens, high.player.motor))

    def model(self, leave):
        if self.current is False or self.current != leave:
            early = high.early.make(self.images, self.games, leave)[1]['rgb']
            if leave is None:
                trained = self.high
            else:
                trained = direct.high.prior.fit.practice(self.games, leave), self.high[1]
            self.value = direct.Library(early, trained, self.low, self.wide, direct.learn(self.games, leave))
            self.current = leave
        return self.value


def parameters(models, m, p, start, image, limits):
    at, t, j = start+4, m['t'], m['j']
    library = models.model(m['i'] if m['panel'] == 909 else None)
    ready = models.home
    if 'estimate' in image:
        hint = image['estimate']
    else:
        x = high.player.predict(library.early, image, True)
        hint = None if x is None else x.tolist()
    ordinary = prior.replay(models.archive, np.array(m['f']), m['revision'], ready, limits)
    reference = np.array(p['obs'][t][3][:5])
    original = ordinary
    if m['panel'] == 1970 and (sign := direct.low.choice(hint)):
        _, original, _ = direct.low.drive(models.low, models.classic, ready, reference, sign, m['f'], ordinary, limits)
    else:
        np.testing.assert_allclose(reference, ready, atol=1.e-9, rtol=0.)
    stop = min(len(p['actions'])-t, 46)
    if hit := p['placements']['delivered'][j]['near_contact']:
        stop = min(stop, hit['step']-t)
    np.testing.assert_allclose(original[:stop], np.asarray(p['actions'][t:t+stop])[:, :5], atol=1.e-9, rtol=0.)
    before = np.asarray(p['actions'][start:t])[:, :5]
    return library, ready, hint, ordinary, original, before


def prep(factory, variant, m, p, start, limits, params):
    library, ready, hint, ordinary, original, before = params
    at, t = start+4, m['t']
    actor = factory(library, ready, p['obs'][at][3], before[3], limits, hint, variant)
    if actor.idle:
        prefix = before
    else:
        curve = np.array([actor.prepare(o[0], o[1]) for o in p['obs'][at:t]])
        prefix = np.vstack([before[:4], curve])
    branch = actor.cue(np.array(m['f']))
    return prefix, actor, branch


class Issue:
    def __init__(self, actor, obs, ordinary):
        self.actor, self.obs, self.ordinary = actor, obs, ordinary
        self.refs = []

    def __call__(self, k, q, ref):
        if k >= 46:
            return np.zeros(5)
        self.refs.append(ref.tolist())
        packet = self.obs[k][1] if k < len(self.obs) else None
        return self.actor.command(packet, self.ordinary[k], q, ref)


def evaluate(court, m, p, start, image, begin, end, models, factory=direct.Move, variants=VARIANTS):
    params = parameters(models, m, p, start, image, court.limits)
    library, ready, hint, ordinary, original, before = params
    groups, unique = {}, {}
    index, records, details = {}, [], dict(hint=hint)
    actors = {}
    prefix = dict(original=before)
    groups[before.tobytes()] = ['original']
    for name in variants:
        commands, actor, label = prep(factory, name, m, p, start, court.limits, params)
        prefix[name] = commands
        details[name] = dict(label=label, bridge=actor.bridge, trigger=actor.trigger,
                             cue=actor.ref.tolist() if not actor.idle else ready.tolist())
        # All future behavior of the first pilot's alternatives is determined
        # by the same prepared state and the presence or absence of revision.
        signature = (commands.tobytes(), label, actor.trigger,
                     name if factory != direct.Move else None)
        if signature in unique:
            actors[name] = unique[signature]
            continue
        unique[signature] = name
        actors[name] = actor
        groups.setdefault(commands.tobytes(), []).append(name)
    for labels in groups.values():
        commands = prefix[labels[0]]
        state, reason, history = court.advance(begin, end, commands)
        if reason:
            for label in labels:
                index[label] = len(records)
                records.append(dict(reason=reason, history=np.array(history).tolist(), grades=[],
                                    tape=np.vstack([commands, np.zeros_like(ordinary)]).tolist()))
            continue
        runners = {}
        for name in labels:
            if name == 'original':
                runners[name] = env.fixed(original)
            else:
                np.testing.assert_allclose(state['ref'][:5], details[name]['cue'], atol=1.e-8, rtol=0.)
                runners[name] = Issue(actors[name], p['obs'][m['t']:m['t']+46], ordinary)
        outputs = court.run(state, runners)
        for name, b in outputs.items():
            index[name] = len(records)
            b.update(reason=None, history=np.array(history).tolist(), tape=np.vstack([commands, b['tape']]).tolist())
            g = b['grades'][0]
            g['radius'] = g['exit'][8] if g['hit'] else None
            if name != 'original':
                actor = actors[name]
                b.update(refs=runners[name].refs, after=actor.after, revised=actor.revised,
                         final=actor.kind)
                if actor.revised is not None and g['hit']:
                    assert actor.revised < g['approach'][0]*60.
            records.append(b)
    assert index['original'] == 0
    baseline = records[0]
    assert baseline['grades'][0]['win'] == m['won']
    assert baseline['grades'][0]['hit'] == (p['placements']['delivered'][m['j']]['near_contact'] is not None)
    np.testing.assert_allclose(baseline['history'], [o[2][:5] for o in p['obs'][start:m['t']+1]],
                               atol=1.e-7, rtol=0.)
    for name, actor in actors.items():
        if isinstance(actor, str):
            index[name] = index[actor]
    mapping = {key:index[key] for key in ('original', *variants)}
    return dict(m=m, start=start, details=details, branches=records, index=mapping)


def summary(row):
    def award(b):
        g = b['grades']
        return '!' if b['reason'] else 'S' if all(q['win'] for q in g) else 'W' if g[0]['win'] else '+' if g[0]['hit'] else '-'
    values = ''.join(award(row['branches'][i]) for i in row['index'].values())
    m = row['m']
    print(m['i'], m['j'], row['details']['base']['label'], values, round(cpu(), 2), flush=True)


def run(panel, path, files, factory=direct.Move, variants=VARIANTS):
    assert not path.exists()
    models = Models(files)
    rows = []
    with env.court(files) as court:
        for example in source.cases(panel, files):
            row = evaluate(court, *example, models, factory, variants)
            rows.append(row)
            if len(rows)%10 == 0 or not row['m']['won'] or any(
                    b['reason'] or not b['grades'][0]['win'] for b in row['branches']):
                summary(row)
        store(path, files, panel=panel, rows=rows, checks=court.checks, limits=court.limits.tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(6800)
    run(909, PILOT, set())
