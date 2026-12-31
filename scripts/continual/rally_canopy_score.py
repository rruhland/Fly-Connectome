"""Reissue every practice and transfer movement and audit paired native outcomes."""
from pathlib import Path
import json
from time import thread_time_ns

import numpy as np

from . import rally_canopy_transfer as transfer, rally_canopy_live as live
from . import rally_rebuild_score as prior
from .rally_canopy_transfer import study, fit, player, pins, read, ROOT
from .rally_rebuild_score import source, branch, measured
from .rally_canopy_teacher import PRACTICE, META, cpu

REPORT = ROOT/'results.json'


def stream(model, ready, limits, p, start, t, hint, f, ordinary):
    trigger = start+4
    before = np.array(p['actions'][start:trigger])[:, :5]
    obs = p['obs']
    high = live.High(model, ready, np.array(obs[trigger][3]), before[-1], limits, hint)
    prefix = [high.prepare(r[0], r[1]) for r in obs[trigger:t]]
    route = high.cue(f)
    issued = [high.command(obs[t+k][1] if t+k < len(obs) else None, u) for k, u in enumerate(ordinary)]
    return np.vstack([before, prefix, issued]), route


def issue(data, games, archive, sampler, bank, images, task):
    prior.checked(data)
    limits = np.asarray(data['limits'])
    rows = {(r['m']['i'], r['m']['j']): r for r in data['rows']+data['unchanged']}
    assert len(rows) == sum(len(g['requests'])-1 for g in games)
    practice = read(PRACTICE)['games']
    old_images = read(study.early.IMAGES)['games']
    check = task == 'transfer'
    if check:
        assert len(rows) == len(data['rows']) == 113
        assert {g['points'][0]['card']['id'] for g in practice}.isdisjoint(
            g['points'][0]['card']['id'] for g in games)
        deployed = live.load()
    else:
        assert len(rows) == 159
    reissued = 0
    timing = []
    routes = {}
    for i, g in enumerate(games):
        leave = None if check else i
        params = study.early.make(old_images, practice, leave)
        ready = player.ready_posture(practice if check else practice[:i]+practice[i+1:])
        if task == 'calibrated':
            deployed = fit.practice(practice, leave), bank
        p, = g['points']
        for j, req in enumerate(g['requests'][1:], 1):
            row = rows.pop((i, j))
            m = row['m']
            start = g['requests'][j-1]['recovery']+4
            t = req['tick']
            assert m['t'] == t and m['f'] == req['choice']['f'] and m['revision'] == req['revision']
            delivery = p['placements']['delivered'][j]
            assert m['won'] == delivery['near_landed'] and m['uid'] == p['card']['id']
            assert m['credit'] == next(k for k in range(start, t) if p['obs'][k][0])
            assert m['first'] == next(k for k in range(m['credit'], t+1)
                                      if p['obs'][k][1] and p['obs'][k][1][4] < -.85)
            np.testing.assert_array_equal(ready, p['obs'][t][3][:5])
            f = np.array(m['f'])
            ordinary = prior.replay(archive, f, req['revision'], ready, limits)
            n = min(46, len(p['actions'])-t, req.get('recovery', t+46)-t)
            np.testing.assert_array_equal(ordinary[:n], np.asarray(p['actions'][t:t+n])[:, :5])
            before = np.array(p['actions'][start:t])[:, :5]
            full = np.vstack((before, ordinary))
            image = images[i]['rows'][j-1]
            assert image['start'] == start and image['end'] == t
            assert image['ball'] == [o[1] for o in p['obs'][start:t]]
            lens = dict(start=start, end=t, ball=image['ball'][:5], blade=image['blade'][:3]+[None, None])
            issued, note = sampler(m, p, lens, limits, params, bank, ready, full)
            assert note == row['details']
            if 'index' in row:
                assert set(issued) == set(row['index'])
                old = branch(row, 'base')
                np.testing.assert_allclose(old['history'], [o[2][:5] for o in p['obs'][start:t+1]], atol=1.e-7, rtol=0.)
                assert old['grades'][0]['win'] == m['won']
                assert old['grades'][0]['hit'] == (delivery['near_contact'] is not None)
            for label, command in issued.items():
                np.testing.assert_array_equal(command, branch(row, label)['tape'] if 'index' in row else full)
                reissued += 1
            if 'joint' in issued and live.use(note['lens']):
                then = thread_time_ns()
                u, direction = stream(deployed, ready, limits, p, start, t, note['lens'], f, ordinary)
                timing.append((thread_time_ns()-then)/1000.)
                np.testing.assert_array_equal(u, issued['joint'])
                routes.setdefault(direction, []).append(row)
    assert not rows
    return dict(sequences=reissued, streamed=len(timing),
                whole_reply_us=np.percentile(timing, [50, 95, 100]).tolist() if timing else None), routes


def subset(rows, mode):
    b = [branch(r, mode) for r in rows]
    wins = np.asarray([[g['win'] for g in item['grades']] if item['grades'] else [False]*3 for item in b])
    hits = [item['grades'][0] for item in b if item['grades'] and item['grades'][0]['hit']]
    x = [abs(r['m']['f'][0]) for r in rows]
    return dict(n=len(rows), wins=wins.sum(0).tolist(), stable=int(wins.all(1).sum()), touch=len(hits),
                median_radius_mm=float(1000.*np.median([g['radius'] for g in hits])) if hits else None,
                median_vertical=float(np.median([g['exit'][4] for g in hits])) if hits else None,
                spread=np.percentile(x, [0, 50, 100]).tolist(), gained_without_prior_touch=sum(
                    not branch(r, 'base')['grades'][0]['hit'] and bool(w[0]) for r, w in zip(rows, wins)))


def axes(rows, mode):
    velocity = {'issued': [], 'measured': []}
    for r in rows:
        n = min(len(measured(b)) for b in r['branches'])
        if n >= 4:
            b = branch(r, mode)
            velocity['issued'].append(np.asarray(b['tape'])[:n-1])
            velocity['measured'].append(np.diff(measured(b)[:n], axis=0)*60.)
    answer = {}
    for key, vals in velocity.items():
        speed = np.sqrt(np.mean(np.vstack(vals)**2, axis=0))
        jerk = 3600.*np.sqrt(np.mean(np.vstack([np.diff(v, 2, axis=0) for v in vals])**2, axis=0))
        answer[key] = dict(speed=speed.tolist(), jerk=jerk.tolist(), jerk_per_speed=(jerk/speed).tolist())
    return answer


def report(data, routes, task):
    scores = prior.summarize(data, read(study.CUTS) if task != 'transfer' else None)
    all_rows = data['rows']+data['unchanged']
    for mode, score in scores.items():
        score['central'] = [sum(branch(r, mode)['grades'][0]['win'] if 'index' in r else r['m']['won']
                                 for r in all_rows if abs(r['m']['f'][0]) < .15),
                            sum(abs(r['m']['f'][0]) < .15 for r in all_rows)]
        score['axes'] = axes(data['rows'], mode)
        score['routes'] = {key: subset(selected, mode) for key, selected in routes.items()}
    return scores


def run():
    assert not REPORT.exists()
    files = {Path(__file__), Path(prior.__file__), Path(prior.metrics.__file__), Path(source.__file__),
             Path(prior.ordinary.__file__), source.HISTORY[914], *source.TRAIN}
    live.load(files)
    bank = fit.parameters()
    inputs = [('initial', study.OUT, study.plans, bank[0]),
              ('calibrated', fit.OUT, fit.pilot(bank), bank),
              ('transfer', transfer.OUT, transfer.comparisons(bank), bank)]
    archive = (*source.bank(), None)
    meta = json.loads(META.read_bytes())
    assert pins(meta['pins']) == meta['pins']
    files.update([META, *map(Path, meta['pins'])])
    records = {}
    for task, path, sampler, model in inputs:
        panel = 914 if task == 'transfer' else 909
        images = read(study.early.IMAGES.with_name('camera-%d.json.gz'%panel))['games']
        games = read(PRACTICE if panel == 909 else source.HISTORY[914])['games']
        data = read(path)
        files.update([path, *map(Path, data['pins'])])
        proof, routes = issue(data, games, archive, sampler, model, images, task)
        if task == 'initial':
            routes = dict(lift=[r for r in data['rows'] if r['details']['active']])
        scores = report(data, routes, task)
        records[task] = dict(scores=scores, proof=proof, checks=data['checks'], cpu=data['cpu'])
        print(task, proof, data['checks'], data['cpu'], flush=True)
        for name, result in scores.items():
            print(name, result['legal'], result['stable'], result['central'], result['high'], flush=True)
    REPORT.write_text(json.dumps(dict(records=records, pins=pins(files), acquisition_cpu=meta['cpu'],
                                      bank_cpu=json.loads(live.INDEX.read_bytes())['cpu'], cpu=cpu()),
                                  indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
