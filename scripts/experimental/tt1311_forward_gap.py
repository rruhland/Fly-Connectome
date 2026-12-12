"""Separate direction and size of the measured velocity change on fast returns."""
from pathlib import Path

import numpy as np

from . import tt1065_rotary_transfer as model
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1311_forward_gap')
SRC = Path('artifacts/tt1280_speed_practice/summary.json')
COURT = Path('artifacts/tt1286_court_games')


def contacts(arm, pt, k):
    w = pt['windows'][k]
    h = pt['placements']['delivered'][k]['near_contact']
    if not h:
        return None
    e = next(e for e in pt['events'] if e['step'] >= h['step'] and
             e['kind'] == 'separation' and e.get('collider') == 'learner_racket')
    delta = np.subtract(e['velocity'], h['incoming'])
    size = float(np.linalg.norm(delta))
    # The last complete encoder interval before contact ends at tick h.step - 1.
    j = h['step'] - w['t'] - 1
    assert 1 <= j < len(w['ticks']) and j/60 < h['time'] - w['t']/60 + 1e-9
    prev, now = arm.pose(np.array([t['q'] for t in w['ticks'][j-1:j+1]]))
    normal = now[3:] * np.sign(now[4])
    velocity = (now[:3] - prev[:3]) * 60
    return dict(incoming=h['incoming'], outgoing=e['velocity'], height=h['ball'][2],
                size=size, direction=float(delta[1]/size), tick=j,
                blade_y=float(velocity[1]), blade_up=float(normal[2]),
                blade_velocity=velocity.tolist(), normal=normal.tolist(),
                closing=float((velocity-h['incoming']) @ normal))


def split(win, loss):
    """Identity for forward speed differences, averaging both substitution orders."""
    yi = win['incoming'][1] - loss['incoming'][1]
    size = (win['size'] - loss['size']) * (win['direction'] + loss['direction']) * .5
    direction = (win['direction'] - loss['direction']) * (win['size'] + loss['size']) * .5
    total = win['outgoing'][1] - loss['outgoing'][1]
    assert abs(yi + size + direction - total) < 1e-9
    return yi, size, direction, total


def relative(win, loss):
    """Separate closing speed into incident ball, blade motion and face orientation."""
    normal = np.mean([win['normal'], loss['normal']], axis=0)
    incoming = -np.subtract(win['incoming'], loss['incoming']) * normal
    blade = np.subtract(win['blade_velocity'], loss['blade_velocity']) * normal
    average = np.mean([np.subtract(x['blade_velocity'], x['incoming']) for x in (win, loss)], axis=0)
    angle = np.subtract(win['normal'], loss['normal']) * average
    result = np.stack([incoming, blade, angle])
    assert abs(result.sum() - (win['closing'] - loss['closing'])) < 1e-9
    return result


def compare(rows):
    legal, faults = [[r['contact'] for r in rows if r['contact'] and r['paid'] == paid]
                     for paid in (True, False)]
    means = np.mean([split(a, b) for a in legal for b in faults], axis=0)
    approach = np.mean([relative(a, b) for a in legal for b in faults], axis=0)
    def summary(part):
        return dict(n=len(part), **{k:float(np.mean([r[k] for r in part])) for k in
                    ('size', 'direction', 'blade_y', 'blade_up', 'closing')})
    return dict(legal=summary(legal), faults=summary(faults),
                closing=dict(zip(('ball', 'blade', 'normal'), approach.tolist())),
                difference=dict(zip(('incoming', 'size', 'direction', 'total'), means.tolist())))


def run():
    files = {Path(__file__), Path(model.__file__), model.MODEL, SRC, COURT/'prior.json'}
    arm = model.Arm()
    rows = []
    seen = set()

    def add(group, f, pt, k):
        files.add(f)
        sig = digest_json(pt['windows'][k]['ticks'][:7])
        rows.append(dict(group=group, launch=pt['card']['id'], k=k, source=sig,
                         repeat=sig in seen, paid=pt['credit'][k]['legal'],
                         contact=contacts(arm, pt, k)))
        seen.add(sig)

    for r in _read(SRC)['rows']:
        f = Path(r['f'])
        add(1280, f, _read(f)['points'][r['j']], r['k'])
        assert rows[-1]['source'] == r['source']
    for i, digest in enumerate(_read(COURT / 'prior.json')['files']):
        f = COURT / f'prior-{i:02}.json.gz'
        assert _hash(f) == digest
        for pt in _read(f)['points']:
            for k, w in enumerate(pt['windows']):
                x = w['ticks'][0]['x']
                if k and x is not None and x[4] < -4.25:
                    add(1286, f, pt, k)
    stats = {}
    for group in (1280, 1286):
        sample = [r for r in rows if r['group'] == group and not r['repeat']]
        low = [r for r in sample if r['contact'] and r['contact']['height'] < 1.04]
        stats[group] = dict(all=compare(sample), below_104=compare(low))
    ROOT.mkdir(exist_ok=True)
    _write(ROOT / 'summary.json', dict(records=rows, stats=stats,
           pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in sorted(files)}))
    print(stats)


if __name__ == '__main__':
    run()
