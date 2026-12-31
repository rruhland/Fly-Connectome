"""CL1980. Pair the joint controller with alternatives, retaining original commands."""
from copy import copy
from pathlib import Path
import sys
import numpy as np

from . import rally_handover_pilot as pilot, rally_handover_focus as focus
from .rally_handover_pilot import source, prior, env, cpu, store, ROOT, pins


def cases(panel, files):
    if panel != 1979:
        yield from source.cases(panel, files)
        return
    from . import rival_rise_capture as fresh
    files.update([Path(fresh.__file__), Path(source.__file__), source.PLAN])
    for begin, end, p, t, meta, _ in fresh.cases(0, files):
        start = meta['start']-4
        m = source.metadata(panel, meta['i'], meta['j'], p, start, t, meta['r'])
        m.update(point=meta['p'], offset=meta['offset'], recovery=meta['r'].get('recovery'))
        trial = meta['trial']
        image = dict(estimate=trial['guess'], branch=trial.get('branch', 'skip'))
        yield m, p, start, image, begin, end


def parameters(models, m, p, start, image, limits):
    if m['panel'] != 1979:
        return pilot.parameters(models, m, p, start, image, limits)
    t = m['t']
    library = models.model(None)
    ready = models.home
    ordinary = prior.replay(models.archive, np.array(m['f']), m['revision'], ready, limits)
    before = np.asarray(p['actions'][start:t])[:, :5]
    return library, ready, image['estimate'], ordinary, None, before


def signature(actor, p, m, ordinary):
    """The high routine stays invariant. Only the low variants can differ here."""
    if actor.tall is not None:
        return ('high', actor.kind)
    twin = copy(actor)
    if hasattr(actor, 'gap'):
        twin.gap = actor.gap.copy()
    obs = p['obs'][m['t']:m['t']+46]
    issue = pilot.Issue(twin, obs, ordinary)
    null = np.zeros(5)
    return tuple(np.asarray([issue(k, null, null) for k in range(46)]).tobytes() for _ in (0,))


def verify_joint(r, p, image):
    b = prior.branch(r, 'base')
    m = r['m']
    start, t = r['start'], m['t']
    assert r['details']['base']['label'] == image['branch']
    stop = min(len(p['actions']), t+46, (m['recovery'] or t+46+m['offset'])-m['offset'])
    if hit := p['placements']['delivered'][m['j']]['near_contact']:
        stop = min(stop, hit['step'])
    np.testing.assert_allclose(np.array(b['tape'])[:stop-start], np.array(p['actions'][start:stop])[:, :5],
                               atol=1.e-9, rtol=0.)


def evaluate(court, example, models, factory, roles):
    m, p, start, image, begin, end = example
    params = parameters(models, m, p, start, image, court.limits)
    library, ready, hint, ordinary, original, before = params
    joint = m['panel'] == 1979
    groups, unique, prefix, actors = {}, {}, {}, {}
    index, records, details = {}, [], dict(hint=hint)
    if not joint:
        prefix['original'] = before
        groups[before.tobytes()] = ['original']
    for name in roles:
        commands, actor, label = pilot.prep(factory, name, m, p, start, court.limits, params)
        prefix[name] = commands
        details[name] = dict(label=label, bridge=actor.bridge, trigger=actor.trigger,
                             cue=actor.ref.tolist() if not actor.idle else ready.tolist())
        sig = (commands.tobytes(), signature(actor, p, m, ordinary))
        if sig in unique:
            actors[name] = unique[sig]
            continue
        actors[name] = actor
        unique[sig] = name
        groups.setdefault(commands.tobytes(), []).append(name)
    for labels in groups.values():
        commands = prefix[labels[0]]
        state, reason, history = court.advance(begin, end, commands[4:] if joint else commands)
        if joint:
            history = np.vstack([[o[2][:5] for o in p['obs'][start:start+4]], history])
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
                runners[name] = pilot.Issue(actors[name], p['obs'][m['t']:m['t']+46], ordinary)
        outputs = court.run(state, runners)
        for name, b in outputs.items():
            index[name] = len(records)
            b.update(reason=None, history=np.array(history).tolist(), tape=np.vstack([commands, b['tape']]).tolist())
            g = b['grades'][0]
            g['radius'] = g['exit'][8] if g['hit'] else None
            if name != 'original':
                a = actors[name]
                b.update(refs=runners[name].refs, after=a.after, revised=a.revised, final=a.kind)
                if a.revised is not None and g['hit']:
                    assert a.revised < g['approach'][0]*60.
            records.append(b)
    if joint:
        index['original'] = index['base']
    assert index['original'] == 0
    baseline = records[0]
    assert baseline['grades'][0]['win'] == m['won']
    assert baseline['grades'][0]['hit'] == (p['placements']['delivered'][m['j']]['near_contact'] is not None)
    np.testing.assert_allclose(baseline['history'], [o[2][:5] for o in p['obs'][start:m['t']+1]],
                               atol=1.e-7, rtol=0.)
    for name, actor in actors.items():
        if isinstance(actor, str):
            index[name] = index[actor]
    mapping = {key:index[key] for key in ('original', *roles)}
    row = dict(m=m, start=start, details=details, branches=records, index=mapping)
    if joint:
        verify_joint(row, p, image)
    return row


def run(panel, path, files, factory, roles):
    assert not path.exists()
    files.add(Path(__file__))
    models = pilot.Models(files)
    rows = []
    with env.court(files) as court:
        for example in cases(panel, files):
            row = evaluate(court, example, models, factory, roles)
            rows.append(row)
            if len(rows)%10 == 0 or not row['m']['won'] or any(
                    b['reason'] or not b['grades'][0]['win'] for b in row['branches']):
                pilot.summary(row)
        store(path, files, panel=panel, rows=rows, checks=court.checks, limits=court.limits.tolist())


def path(panel):
    return ROOT/('focus_%d.json.gz'%panel)


if __name__ == '__main__':
    sys.setrecursionlimit(7000)
    panel = int(sys.argv[1])
    assert panel in (909, 914, 1979)
    files = focus.files()
    if panel != 909:
        files.add(path(909))
    run(panel, path(panel), files, focus.Focus, focus.ROLES)
