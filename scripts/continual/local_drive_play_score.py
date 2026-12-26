"""CL1543. Separate physical signed delivery from native awards and stability."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import local_drive_play as play, local_drive_native as native, signed_response_archive as archive


def delivery(trials, key):
    drive, loft, shift, good = map(np.stack, zip(*(play.effects(np.array(r[key]))
                                                  for r in trials), strict=True))
    signed = drive*[1., -1.]
    return dict(median_drive=np.median(drive, 0).tolist(),
                median_loft=np.median(loft, 0).tolist(),
                median_center=np.median(shift, 0).tolist(),
                correct_sign=(signed > 0.).sum(0).tolist(),
                speed=(signed >= .05).sum(0).tolist(),
                loft=(loft <= .5).sum(0).tolist(),
                center=(shift <= 3.).sum(0).tolist(),
                protected=good.sum(0).tolist(), paired=int(good.all(1).sum())), good


def awards(legal, choices):
    base = legal[:, :, 0]
    picked = np.stack([v[:, i] for i, v in zip(choices, legal, strict=True)])
    return dict(legal=picked.sum(0).tolist(), stable=int(picked.all(1).sum()),
                saves=(picked & ~base).sum(0).tolist(), losses=(base & ~picked).sum(0).tolist(),
                stable_new=int((picked.all(1) & ~base.all(1)).sum()),
                stable_lost=int((base.all(1) & ~picked.all(1)).sum()),
                sustained_save=int((picked.all(1) & ~base[:, 0]).sum()))


def public_gap(game, pose, shift):
    """Post-hoc estimate on the original trajectory using only public observations."""
    point = game['points'][-1]
    r = game['requests'][1]
    tick = r['tick']-sum(len(p['obs']) for p in game['points'][:-1])
    at = round(r['clock'])
    samples = []
    for j in range(at-3, at+5):
        _, x, q, _ = point['obs'][tick+j]
        if x is None:
            continue
        face = pose(q)[0]
        n = face[3:]*np.sign(face[4])
        offset = x[:3]-face[:3]-shift
        gap = offset@n-.026
        transverse = offset-(offset@n)*n
        samples.append((j, gap, transverse))
    for (i, a, left), (j, b, right) in zip(samples, samples[1:]):
        if a >= 0. > b and j == i+1:
            f = a/(a-b)
            return dict(read=i+f, offset_mm=1000*np.linalg.norm(left+f*(right-left)),
                        forward_six_later=point['obs'][tick+at+6][1][4])
    return None


def summarize(rows):
    legal = np.array([[t['legal'] for t in r['trials']] for r in rows])
    nominal = [row['trials'][0] for row in rows]
    predicted, call = delivery(nominal, 'predicted')
    measured, got = delivery(nominal, 'measured')
    names = ('unchanged', 'positive', 'negative')
    scores = {role: awards(legal, [i]*len(rows)) for i, role in enumerate(names)}
    scores['guarded'] = awards(legal, call[:, 0].astype(int))
    gain = scores['positive']
    passes = (measured['paired'] >= 12 and not gain['stable_lost'] and gain['sustained_save'] > 0
              and all(gain['stable'] > scores[r]['stable'] and gain['legal'][0] > scores[r]['legal'][0]
                      for r in ('unchanged', 'negative')))
    residual = {k: np.percentile(np.linalg.norm(np.array([r[k] for r in nominal]), axis=2),
                                 [0, 50, 100]).tolist() for k in ('ref_at', 'ref_end')}
    high = [t for t in nominal if t['lag'][1] >= 5.2/60]
    return dict(predicted=predicted, measured=measured, scores=scores,
                predicted_and_delivered=(call & got).sum(0).tolist(),
                reference_offset_rad=residual, high_lag=len(high),
                high_delivery=delivery(high, 'measured')[0] if high else None,
                contacts=np.sum([r['hit'] for r in nominal], axis=0).tolist(),
                passes=bool(passes))


def run():
    start = process_time()
    from scripts.experimental import tt1065_rotary_transfer as body
    trials = play.ROOT/'trials.json.gz'
    data = archive.read(trials)
    assert all(archive.digest(k) == h for k, h in data['pins'].items())
    summary = summarize(data['rows'])
    games = archive.read(native.PANEL)['games']
    with np.load(archive.SHIFT) as f:
        shift = f['shift']
    pose = body.Arm().pose
    failures = {}
    for r in data['rows']:
        game = games[r['game']]
        assert r['id'] == game['points'][-1]['card']['id']
        assert bool(r['trials'][0]['legal'][0]) == (len(game['requests']) > 2)
        if not r['trials'][0]['legal'][0]:
            failures[str(r['id'])] = public_gap(game, pose, shift)
    result = dict(summary=summary, exploratory_public_faults=failures,
                  pins={str(p): archive.digest(p) for p in
                        (trials, Path(__file__).relative_to(Path.cwd()))},
                  native_cpu=data['cpu'], score_cpu=process_time()-start)
    (play.ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result)


if __name__ == '__main__':
    run()
