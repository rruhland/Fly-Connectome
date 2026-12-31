"""Secondary CL1940 paired comparison on the same public observation stream."""
import json
from pathlib import Path
import numpy as np

from . import posture_reserve_score as score
from .posture_reserve_score import ROOT, panel, native, digest, pins, read, grade

PLAN = ROOT/'READOUT.md'
LOCK = '8254047adeb14507cb45aecc00c1b8ebbb939455a91c4921f7e944c6d54155ab'
OUT = ROOT/'readout.json'
ROLES = ('frozen', 'carry', 'reset', 'empty', 'wrong', 'inward_late')


def online(rows, practice, role):
    x, y = practice.x, practice.y
    if role == 'empty':
        x, y = x[:0], y[:0]
    if role == 'wrong':
        y = np.roll(y, 19)
    correct, choice = [], []
    for r in rows:
        m = r['meta']
        if role == 'reset' and m['j'] == 1:
            x, y = practice.x, practice.y
        packet = practice.packet(m['outgoing'])
        if role == 'inward_late':
            first = next((v for v in m['packets'] if v and v[4] < -.85), None)
            right = first is None or first[0]+.6*first[3] >= 0.
        else:
            d = (x-packet)/practice.scale
            right = np.exp(-.25*np.sum(d*d, axis=1))@y >= 0.
        choice.append('plus' if right else 'minus')
        if role == 'frozen':
            assert r['index'][choice[-1]] == r['index']['learned']
        target = np.sign(m['f'][0])
        correct.append(right == (target > 0))
        if role in ('carry', 'reset', 'empty', 'wrong'):
            x = np.vstack((x, packet))
            y = np.append(y, target)
    return np.array(correct), choice


def summarize(rows, practice, role):
    correct, choice = online(rows, practice, role)
    active = np.array([r['details']['active'] for r in rows])
    earlier = np.array([r['meta']['i'] < 6 for r in rows])
    wins = np.array([grade(r, k)[0] for r, k in zip(rows, choice, strict=True)])
    base = np.array([grade(r, 'base')[0][0] for r in rows])
    nominal = wins[:, 0]
    frozen = np.array([r['details']['guess'] >= 0 for r in rows])
    return dict(side=int(correct.sum()), active=int(correct[active].sum()),
                changed=int((frozen != (np.array(choice) == 'plus')).sum()),
                legal=int(nominal.sum()), gained=int((nominal & ~base).sum()), lost=int((~nominal & base).sum()),
                stable=int(wins.all(1).sum()), first=int(nominal[earlier].sum()), original_first=int(base[earlier].sum()),
                choices=choice)


def run():
    assert digest(PLAN) == LOCK
    rows = read(panel.OUT)['rows']
    practice = panel.Direction(read(native.phase.TRAIN)['games'])
    result = {role: summarize(rows, practice, role) for role in ROLES}
    files = [Path(__file__), Path(score.__file__), Path(panel.__file__), panel.OUT, native.phase.TRAIN, PLAN]
    OUT.write_text(json.dumps(dict(roles=result, pins=pins(files)), indent=2)+'\n')
    for k, r in result.items():
        print(k, {name: v for name, v in r.items() if name != 'choices'})


if __name__ == '__main__':
    run()
