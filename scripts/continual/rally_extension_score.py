"""CL1974. Independent issue of public five-axis commands and paired scoring."""
from pathlib import Path
import json

import numpy as np

from . import rally_extension_pilot as pilot, rally_extension_challenge as dev
from . import rally_extension_confirm as test, rally_canopy_score as prior
from .rally_extension_court import ROOT, PLAN, PRACTICE, CUTS, source, read, pins, cpu, cases, previous, index, branch, checked
from .rally_canopy_score import player as original
from .rally_rebuild_score import summarize
from .rally_extension_capture import player

REPORT = ROOT/'results.json'


def handout(panel, files):
    data = read(previous(panel))
    checked(data)
    path = pilot.OUT if panel == 909 else dev.OUT
    observed = read(path)
    assert pins(observed['pins']) == observed['pins']
    files.update({path, *map(Path, observed['pins']), previous(panel), *map(Path, data['pins'])})
    return data, observed


def exercise(panel, data, shots, files):
    """Stream the public controller over both starting histories and reconstructed references."""
    model = player.load(files)
    training = read(PRACTICE)['games'] if panel == 909 else None
    last_game = None
    records = {(r['m']['i'], r['m']['j']):r for r in shots['rows']}
    count = 0
    limits = np.asarray(shots['limits'])
    for r, p, states in cases(panel, files):
        m = r['m']
        if not pilot.select(r, model[1]):
            continue
        if training is not None and m['i'] != last_game:
            last_game = m['i']
            model = player.prior.fit.practice(training, last_game), model[1]
        shot = records.pop((m['i'], m['j']))
        assert shot['m'] == m
        start, t = r['start'], m['t']
        obs = p['obs']
        ordinary = np.asarray(branch(r, 'base')['tape'][-46:])
        for mode, group in shot['roles'].items():
            old = branch(r, mode)
            prefix = np.asarray(old['tape'][:-46])
            state = states[mode]
            assert list(group) == ['matched', *pilot.STYLES]
            for style, b in group.items():
                hand = player.High(model, np.asarray(obs[t][3]), obs[start+4][3], prefix[3], limits,
                                   r['details']['lens'], style=style, wide=mode == 'wide')
                before = np.asarray([hand.prepare(o[0], o[1]) for o in obs[start+4:t]])
                np.testing.assert_array_equal(before, prefix[4:])
                assert hand.cue(np.array(m['f'])) == 'high_front'
                # The diagnostic servo uses the last measured preparation angle at its first read.
                if style == 'servo':
                    hand.forehand.previous_q = np.asarray(old['history'][-2])
                ref = state['ref'][:5]
                np.testing.assert_allclose(hand.arm.ref, ref, atol=1.e-9, rtol=0.)
                np.testing.assert_array_equal(state['q'][:5], b['q'][0])
                for k, q in enumerate(b['q'][:46]):
                    packet = obs[t+k][1] if t+k < len(obs) else None
                    issued = hand.command(packet, ordinary[k], q, ref)
                    np.testing.assert_array_equal(issued, b['tape'][k], err_msg=str((m['i'], m['j'], mode, style, k)))
                    ref = np.clip(ref+limits[0]*issued, *limits[1:])
                if style != 'matched':
                    np.testing.assert_array_equal(b['goal'], hand.forehand.goal)
                    assert b['revision'] == hand.revision
                else:
                    pilot.equivalent(b, old)
                assert len(b['grades']) == 3
                count += 1
    assert not records
    assert shots['checks'] == count*3
    return count


def combine(panel, data, shots):
    """The CL1969 starts, withdrawals and rear drives are identical for all brake variants."""
    records = {(r['m']['i'], r['m']['j']):r for r in shots['rows']}
    together = dict(rows=[], unchanged=data.get('unchanged', []))
    for r in data['rows']:
        m = r['m']
        trial = records.pop((m['i'], m['j']), None)
        choices = dict(base=branch(r, 'base'))
        for mode in ('joint', 'wide'):
            old = branch(r, mode)
            choices[mode+'_matched'] = old
            for style in pilot.STYLES:
                now = old
                if trial is not None:
                    b = trial['roles'][mode][style]
                    now = dict(b, history=old['history'], tape=old['tape'][:-46]+b['tape'], reason=None)
                choices[mode+'_'+style] = now
        index_map = {label:0 if b is choices['base'] else k for k, (label, b) in enumerate(choices.items())}
        merged = dict(m=m, start=r['start'], branches=list(choices.values()), index=index_map,
                      selected=trial is not None)
        together['rows'].append(merged)
    assert not records
    return together


def split(data, label, belongs):
    rows = [r for r in data['rows']+data.get('unchanged', []) if belongs(r['m'])]
    return [sum(bool(branch(r, label)['grades'] and branch(r, label)['grades'][0]['win'])
                if 'index' in r else r['m']['won'] for r in rows), len(rows)]


def summary(data, panel):
    for row in data["rows"]:
        for b in row["branches"]:
            if b["grades"]:
                g = b["grades"][0]
                g.setdefault("radius", g["exit"][8] if g["hit"] else None)
    scores = summarize(data, read(CUTS) if panel == 909 else None)
    high = [r for r in data['rows'] if r['selected']]
    for name, value in scores.items():
        if high:
            value['forehand'] = prior.subset(high, name)
        value['central'] = split(data, name, lambda m: abs(m['f'][0]) < .15)
        value['later'] = split(data, name, lambda m: m['i'] >= 6)
        value['sides'] = [
            split(data, name, lambda m: m['f'][0] <= -.15), split(data, name, lambda m: m['f'][0] >= .15)]
        value['axes'] = prior.axes(data['rows'], name)
    return scores


def verify_test(data, files):
    checked(data)
    record = iter(data['rows'])
    models = test.models(files)
    verified = 0
    limits = np.array(data['limits'])
    for m, p, start, img, _, _ in test.cases(files):
        r = next(record)
        assert r['start'] == start and r['m'] == m
        ordinary, prefix, actors, log = test.prepare(m, p, start, img, models, limits)
        assert r['details'] == log
        r['selected'] = log.get('primary') == 'high_front'
        for label in test.ROLES:
            b = branch(r, label)
            tape = np.asarray(b['tape'])
            np.testing.assert_array_equal(tape[:-46], prefix.get(label, prefix['base']))
            if b['reason']:
                continue
            if label not in actors:
                n = min(46, len(b['q']))
                np.testing.assert_array_equal(tape[-46:][:n], ordinary[:n])
                assert b['grades'][0]['win'] == m['won']
            else:
                hand = actors[label]
                ref = hand.arm.ref
                assert len(b['references']) == min(46, len(b['q']))
                for k, actual in enumerate(b['references']):
                    np.testing.assert_allclose(ref, actual, atol=1.e-9, rtol=0.)
                    obs = p['obs']
                    packet = obs[m['t']+k][1] if m['t']+k < len(obs) else None
                    issued = hand.command(packet, ordinary[k], b['q'][k], actual)
                    np.testing.assert_array_equal(issued, tape[-46+k])
                    ref = np.clip(ref+limits[0]*issued, *limits[1:])
                assert hand.revision == b['revision']
            verified += 1
    assert next(record, None) is None
    return verified


def diagnostics(files):
    from .high_window_paths import TRAJECTORIES
    files.add(TRAJECTORIES)
    records = read(TRAJECTORIES)['rows']
    result = {}
    for panel in (909, 914):
        spans = []
        for m in records:
            if m['panel'] == panel:
                positions = [np.asarray(track) for track in m['tracks']]
                spans.append(1000.*np.ptp([np.interp(1.53, -a[:, 2], a[:, 3]) for a in positions]))
        result[panel] = dict(n=len(spans), spread_mm=np.percentile(spans, [10, 50, 90]).tolist())
    return result


def run():
    assert not REPORT.exists()
    files = test.capture.required()
    files.update([CUTS, Path(__file__), Path(prior.__file__), Path(prior.prior.__file__),
                  Path(prior.prior.metrics.__file__)])
    panels = {}
    for panel in (909, 914, 1102):
        if panel == 1102:
            data = read(test.OUT)
            files.update([test.OUT, *map(Path, data['pins'])])
            count = verify_test(data, files)
            checks = data['checks']
            cost = data['cpu']+read(test.capture.IMAGES)['cpu']
        else:
            old, trials = handout(panel, files)
            count = exercise(panel, old, trials, files)
            data = combine(panel, old, trials)
            prepared = json.loads(index(panel).read_bytes())
            cost = prepared['cpu']+trials['cpu']
            checks = prepared['checks']+trials['checks']
        scores = summary(data, panel)
        panels[panel] = dict(scores=scores, checks=checks, verified=count, cpu=cost)
        print(panel, count, checks, cost, flush=True)
        for name, value in scores.items():
            print(name, value['legal'], value['stable'], value['gains'], value['displaced'], value['high'],
                  value['first_six'], value['first_followup'], flush=True)
    spans = diagnostics(files)
    REPORT.write_text(json.dumps(dict(panels=panels, height=spans, pins=pins(files), cpu=cpu()),
                                 indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
