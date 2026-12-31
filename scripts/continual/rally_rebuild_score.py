"""CL1960. Audit actions and summarize paired replies, without a simulator."""
from pathlib import Path
import json

import numpy as np

from . import intercept_memory as ordinary, rally_reuse_screen as source, rally_reuse_score as metrics
from . import rally_rebuild as direct
from .rally_rebuild_teacher import ROOT, BANK, PRACTICE, CUTS, pins, read, cpu
from .rally_rebuild_pilot import PILOT
from .rally_rebuild_transfer import ROLES

REPORT = ROOT/'results.json'


def branch(row, name):
    return row['branches'][row['index'][name]]


def checked(data):
    assert pins(data['pins']) == data['pins']
    n = 0
    for r in data['rows']:
        assert set(r['index'].values()) == set(range(len(r['branches'])))
        assert r['index']['base'] == 0
        for b in r['branches']:
            assert len(b['tape']) == r['m']['t']-r['start']+46
            assert np.max(np.abs(b['tape'])) <= .8
            if b['reason']:
                assert not b['grades']
                continue
            assert len(b['grades']) == 3
            assert all(not g['win'] or g['hit'] for g in b['grades'])
            np.testing.assert_allclose(b['history'][-1], b['q'][0], atol=1.e-9, rtol=0.)
            n += 3
    assert n == data['checks']


def replay(bank, f, rev, ref, limits):
    tape = ordinary.read(bank, f, ref, limits)
    if rev['changed'] and rev['length'] <= 4:
        fresh = f+rev['gain']*(rev['weight']*np.array(rev['delta']))
        after = ordinary.read(bank, fresh, ref, limits)
        after[4:8] += (after[:4]-tape[:4]).mean(0)
        after[:4] = tape[:4]
        tape = np.clip(after, -.8, .8)
    return tape


def audit(data, practice, games, bank, archive):
    checked(data)
    limits = np.array(data['limits'])
    test = data['rows'][0]['m']['panel'] != 909
    models = {k: direct.Forecast(practice, k) for k in ('carry', 'reset', 'frozen')} if test else {}
    rows = {(r['m']['i'], r['m']['j']): r for r in data['rows']+data.get('unchanged', [])}
    assert len(rows) == sum(len(g['requests'])-1 for g in games)
    if test:
        assert [(r['m']['i'], r['m']['j']) for r in data['rows']] == sorted(rows)
    exposed = reissued = 0
    for i, g in enumerate(games):
        p, = g['points']
        if not test:
            models = {'fixed': direct.Forecast(practice[:i]+practice[i+1:])}
        for model in models.values():
            model.begin()
        for j, request in enumerate(g['requests'][1:], 1):
            r = rows.pop((i, j))
            m = r['m']
            t, credit, first = m['t'], m['credit'], m['first']
            assert t == request['tick'] and m['uid'] == p['card']['id']
            assert m['f'] == request['choice']['f'] and m['revision'] == request['revision']
            old = p['placements']['delivered'][j]
            assert old['near_landed'] == m['won']
            obs = p['obs']
            assert credit == next(k for k in range(g['requests'][j-1]['tick']+1, t) if obs[k][0])
            assert first == next(k for k in range(credit, t+1) if obs[k][1] and obs[k][1][4] < -.85)
            start = first if test else g['requests'][j-1]['recovery']+4
            ref, f = np.asarray(obs[t][3]), np.asarray(m['f'])
            base = replay(archive, f, m['revision'], ref, limits)
            n = min(request.get('recovery', t+46)-t, 46, len(p['actions'])-t)
            np.testing.assert_array_equal(base[:n], np.array(p['actions'][t:t+n])[:, :5])
            full = np.vstack((np.asarray(p['actions'][start:t])[:, :5], base))
            actions = dict(base=full)
            for label, model in models.items():
                detail = r['details'][label] if test else r['details']
                if test:
                    assert detail['count'] == len(model.x)
                    if label == 'carry':
                        assert len(model.x) == len(model.prior[0])+exposed
                actor = direct.Incoming(ref, limits, model, bank)
                movement = np.array([actor.write(x[1]) for x in obs[credit:t]])
                prefix = (movement[first-credit:] if test else
                          np.vstack((np.array(p['actions'][start:credit])[:, :5], movement)))
                assert actor.first == first-credit if t > first else actor.first is None
                if actor.packet is not None:
                    np.testing.assert_array_equal(actor.predicted, detail['prediction'])
                    if label == 'carry':
                        exposed += 1
                else:
                    assert detail['prediction'] is None
                active = actor.cue(f)
                assert detail['active'] == active
                late = direct.renewed(o[1] for o in obs[t:t+n]) if active else None
                if late is not None:
                    assert detail['update'] == [late[0], late[1].tolist()]
                else:
                    assert detail['update'] is None
                fixed = np.vstack((prefix, actor.stroke(f, base, active)))
                revise = np.vstack((prefix, actor.stroke(f, base, active, late)))
                if late is not None:
                    k = late[0]+t-start
                    np.testing.assert_array_equal(fixed[:k], revise[:k])
                if test:
                    actions[label] = revise if late and late[1][1] >= 1.20 else fixed
                    if label == 'carry':
                        actions.update(no_revision=fixed, original_guard=revise)
                else:
                    actions.update(fixed=fixed, revise=revise)
            if 'index' in r:
                assert set(actions) == set(r['index'])
                original = branch(r, 'base')
                assert original['grades'][0]['win'] == m['won']
                assert original['grades'][0]['hit'] == (old['near_contact'] is not None)
                np.testing.assert_allclose(original['history'], [o[2] for o in obs[start:t+1]], atol=1.e-7, rtol=0.)
            for role, tape in actions.items():
                b = branch(r, role) if 'index' in r else None
                np.testing.assert_array_equal(tape, b['tape'] if b else full)
                reissued += 1
    assert not rows
    return dict(reissued=reissued, checks=data['checks'], carried_cues=exposed)


def measured(b):
    return np.asarray(b['history'][:-1]+b.get('q', [])[:46]) if not b['reason'] else np.asarray(b['history'])


def motion(rows, name):
    segments = []
    for r in rows:
        ticks = min(len(measured(b)) for b in r['branches'])
        b = branch(r, name)
        if ticks >= 4:
            segments.append(dict(actions=b['tape'][:ticks-1], obs=[[None, None, q] for q in measured(b)[:ticks]]))
    return metrics.motion([dict(points=segments)])


def summarize(data, baseline=None):
    rows = data['rows']
    modes = tuple(rows[0]['index'])
    base = np.asarray([r['m']['won'] for r in rows])
    later = [] if baseline is None else data['unchanged']
    if later:
        same = {(r['i'], r['j']): r for r in baseline['rows']}
        extra = np.array([[y[0] for y in same[r['m']['i'], r['m']['j']]['wins']] for r in later])
        extra_hits = sum(same[r['m']['i'], r['m']['j']]['hits'][0][0] for r in later)
        assert all(x[0] == r['m']['won'] for x, r in zip(extra, later, strict=True))
    else:
        extra, extra_hits = np.zeros((0, 3), bool), 0
    before = np.r_[base, extra[:, 0]]
    first = np.array([r['m']['i'] < 6 for r in rows+later])
    opening = np.array([r['m']['j'] == 1 for r in rows+later])
    high = np.array([r['m']['f'][1] > 1.20 for r in rows+later])
    answer = {}
    for mode in modes:
        bs = [branch(r, mode) for r in rows]
        graded = np.array([[g['win'] for g in b['grades']] if b['grades'] else [False]*3 for b in bs])
        won = np.vstack((graded, extra))
        now = won[:, 0]
        stable = won.all(1)
        if mode == 'base':
            original = stable
        changes = []
        for i in np.flatnonzero(now != before):
            r = rows[i]
            m = r['m']
            hit_before = branch(r, 'base')['grades'][0]['hit']
            changes.append(dict(i=m['i'], j=m['j'], saved=bool(now[i]), stable=bool(stable[i]),
                                prior_touch=hit_before, prior_stable=bool(original[i]),
                                radius=bs[i]['grades'][0]['radius'] if bs[i]['grades'] else None))
        moving = [r for r in rows if max(r['index'].values())]
        answer[mode] = dict(n=len(now), changed=sum(r['index'][mode] != 0 for r in rows), legal=won.sum(0).tolist(),
            hits=sum(bool(b['grades'] and b['grades'][0]['hit']) for b in bs)+extra_hits,
            gains=int((now & ~before).sum()), displaced=int((~now & before).sum()), differences=changes,
            stable=int(stable.sum()), stable_saved=int((stable & ~before).sum()),
            stable_gains=int((stable & ~original).sum()), stable_lost=int((~stable & original).sum()),
            guards=sum(bool(b['reason']) for b in bs), motion=motion(rows, mode),
            changed_motion=motion(moving, mode), first_six=[int(now[first].sum()), int(first.sum())],
            first_followup=[int(now[opening].sum()), int(opening.sum())], high=[int(now[high].sum()), int(high.sum())])
        if mode in ('carry', 'reset', 'frozen'):
            logs = [r['details'][mode] for r in rows]
            answer[mode].update(active=sum(d['active'] for d in logs),
                different_from_frozen=sum(r['index'][mode] != r['index']['frozen'] for r in rows),
                changed_forecasts=sum(r['details'][mode]['prediction'] != r['details']['frozen']['prediction'] for r in rows),
                us=np.percentile([d['us'] for d in logs], [50, 95, 100]).tolist())
    return answer


def run():
    assert not REPORT.exists()
    files = [Path(__file__), BANK, PRACTICE, CUTS, PILOT, *source.TRAIN, Path(metrics.__file__)]
    practice = read(PRACTICE)['games']
    archive = (*source.bank(), None)
    with np.load(BANK) as z:
        bank = z['keys'], z['codes']
    result, seen = {}, set()
    for panel in (909, 914, 1102):
        path = PILOT if panel == 909 else ROOT/f'transfer_{panel}.json.gz'
        if panel == 1102 and not path.exists():
            continue
        data = read(path)
        games = practice if panel == 909 else read(source.HISTORY[panel])['games']
        ids = {p['card']['id'] for g in games for p in g['points']}
        assert ids.isdisjoint(seen)
        seen |= ids
        files += [path, *data['pins']]
        proof = audit(data, practice, games, bank, archive)
        scores = summarize(data, read(CUTS) if panel == 909 else None)
        result[panel] = dict(audit=proof, scores=scores, cpu=data['cpu'])
        print(panel, proof)
        for mode, s in scores.items():
            print(mode, s['legal'], s['gains'], s['displaced'], s['stable'], s['first_six'], s['first_followup'])
    REPORT.write_text(json.dumps(dict(results=result, pins=pins(files), cpu=cpu()), indent=2)+'\n')


if __name__ == '__main__':
    run()
