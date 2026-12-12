"""Historical counterfactuals. Is the obstacle a borrowed swing or the arm's preparation?"""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1105_replay_physics as A
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1130_crossed_swings')
PLAN = ROOT / 'protocol.json'
TRIALS = ROOT / 'trials.json.gz'
K = 4
TAGS = ['TT957+6', 'TT969+6', 'TT994+6']
COLUMNS = ['drive', 'body', 'both']


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    paths = [Path(__file__), Path(A.__file__), A.PLAN, A.ROOT / 'summary.json']
    pins = _read(A.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in paths})
    _write(PLAN, dict(pins=pins, tags=TAGS, donors=K, columns=COLUMNS,
        method='Every unusual +6 arrival on prior TT969 and TT994. Retrieve four prior '
        'successful unusual responses by TT988 optical distance, only from earlier '
        'cohorts and excluding the same launch. At the same age +6, keep the inbound '
        'ball, table-contact history, partner and court fixed. Cross the current or '
        'donated learner arm state with the current or donated encoder-feedback drive. '
        'Score using TT1105, including every original. No temporal interpolation. '
        'Supplying the donor body includes exact velocity, reference and solver state. '
        'A diagnostic intervention unavailable in play. The historical drive is also '
        'fixed after the change and thus misses later visual feedback.',
        decision='Demand exact original awards. Prioritize matching the body to the '
        'borrowed drive only if together they reach at least half of prior misses on '
        'each roster with greater coverage than the drive alone on both and at least '
        'five additional reachable faults in total. Charge all spoiled wins for first '
        'neighbor selection. No deployment decision or fresh launches.'))


@dataclass
class Response:
    name: str
    launch: int
    leg: int
    key: np.ndarray
    paid: bool
    cut: object
    contact: bool
    drive: np.ndarray
    body: tuple
    start_ref: np.ndarray


def arm_indices(sim):
    model = sim.arena.model
    assert model.na == 0 and len(sim.axes) == 6
    joints = model.actuator_trnid[sim.axes, 0]
    assert len(np.unique(joints)) == 6
    return model.jnt_qposadr[joints], model.jnt_dofadr[joints], sim.axes


def body_fields(sim):
    q, v, ctrl = arm_indices(sim)
    d = sim.arena.data
    return [(d.qpos, q), (d.qvel, v), (d.qacc_warmstart, v), (d.ctrl, ctrl)]


def responses(sim):
    arena = sim.arena
    groups = {tag: [] for tag in TAGS}
    for tag, i, pt, leg, off, args in A.cases(arena):
        if tag not in groups:
            continue
        assert off == 6 and i == len(groups[tag])
        w = pt['windows'][leg]
        key = A.H.project(w)
        tick = w['t'] + off
        d = A.J.direct(args[0], w['ticks'][off-1], w['ticks'][off:], pt['actions'][tick:])
        row = Response(f'{tag}/{i}', pt['card']['id'], leg, key, pt['credit'][leg]['legal'],
                       A.X.R._Cut.capture(arena, args), A.table_contact(pt['events'], tick),
                       d, tuple(array[ind].copy() for array, ind in body_fields(sim)),
                       np.asarray(w['ticks'][0]['ref'][:5]))
        groups[tag].append(row)
    assert list(map(len, groups.values())) == [45, 53, 77]
    return groups


def neighbors(target, bank):
    allowed = [r for r in bank if r.paid and r.launch != target.launch]
    pairs = [(float(np.linalg.norm(r.key - target.key)), r) for r in allowed]
    return sorted(pairs, key=lambda p: p[0])[:K]


def assess(sim, target, source, drives):
    """Only the training referee can perform these swaps."""
    arena = sim.arena
    target.cut.restore(arena)
    if source is not target:
        before = np.r_[arena.ball, arena.velocity]
        for (array, index), values in zip(body_fields(sim), source.body, strict=True):
            array[index] = values
        assert np.array_equal(before, np.r_[arena.ball, arena.velocity])
        assert np.array_equal(arena.joints, source.cut.args[1])
    with A.referee(target.contact):
        verdict = A.P.T.measure(sim, source.cut.args, np.stack(drives))
    return verdict['legal'].tolist(), (verdict['exit'][:, 1] > 0).tolist()


def compare(sim, target, bank):
    nearby = neighbors(target, bank)
    sources = [r for _, r in nearby]
    y, touches = assess(sim, target, target, [target.drive] + [r.drive for r in sources])
    assert y[0] == target.paid
    pairs = []
    for j, (distance, donor) in enumerate(nearby, start=1):
        y2, t2 = assess(sim, target, donor, [target.drive, donor.drive])
        stride = donor.cut.args[4][:5]
        travel = abs(donor.cut.args[3][:5] - target.start_ref) / (.8 * stride)
        pairs.append(dict(donor=donor.name, launch=donor.launch, distance=distance,
                          legal=[y[j], *y2], separated=[touches[j], *t2], ticks=travel.tolist()))
    return dict(target=target.name, launch=target.launch, leg=target.leg, paid=target.paid,
                separated=touches[0], reproduced=y[0], pairs=pairs)


def summary(rows):
    paid = np.array([r['paid'] for r in rows])
    y = np.array([[p['legal'] for p in r['pairs']] for r in rows], bool)
    touch = np.array([[p['separated'] for p in r['pairs']] for r in rows], bool)
    travel = np.array([[max(p['ticks']) for p in r['pairs']] for r in rows])
    possible = y.any(axis=1)
    result = dict(n=len(rows), original=int(paid.sum()), faults=int((~paid).sum()),
                  nearest_saved=y[~paid, 0].sum(0).tolist(),
                  nearest_spoiled=(~y[paid, 0]).sum(0).tolist(),
                  any_saved=possible[~paid].sum(0).tolist(),
                  any_separated=touch[~paid].any(1).sum(0).tolist(),
                  any_six_ticks=(y[~paid] & (travel[~paid, :, None] <= 6.)).any(1).sum(0).tolist(),
                  all_saved=int(possible[~paid].any(1).sum()),
                  lost_even_with_choice=(~possible[paid]).sum(0).tolist(),
                  added_by_body=int((~paid & possible[:, 2] & ~possible[:, 0]).sum()),
                  lost_by_body=int((~paid & ~possible[:, 2] & possible[:, 0]).sum()))
    return result


def run(core):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    arena = A.X.R._world(core)
    rows, stats = {}, {}
    with A.H.U.Y.course(arena), A.H.S.C.NEAR.local.partner.enabled([]):
        sim = A.H.A.L.F.native.Rollout(arena, 1)
        groups = responses(sim)
        bank = groups[TAGS[0]][:]
        for target in bank:
            assert assess(sim, target, target, [target.drive])[0] == [target.paid]
        for tag in TAGS[1:]:
            rows[tag] = [compare(sim, r, bank) for r in groups[tag]]
            stats[tag] = summary(rows[tag])
            bank += groups[tag]
            print(tag, stats[tag], round(process_time(), 2), flush=True)
    _write(TRIALS, rows)
    gains = [v['any_saved'][2] - v['any_saved'][0] for v in stats.values()]
    good = all(v['any_saved'][2]*2 >= v['faults'] for v in stats.values()) and min(gains)>0 and sum(gains)>=5
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), trials=_hash(TRIALS), stats=stats,
             advance=good, labels=175+3*K*130, original_agreement=175, cpu=process_time()))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['design', 'run'])
    parser.add_argument('--core', type=int, default=2)
    args = parser.parse_args()
    if args.command == 'design':
        design()
    else:
        run(args.core)
