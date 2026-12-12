"""Borrow early reference targets and keep the live incumbent swing."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1210_rapid_onset as rapid, tt1251_mixed_pressure as mixed
from . import tt1275_fast_practice as audit
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


ROOT = Path('artifacts/tt1305_preparation_transfer')
PLAN = ROOT/'protocol.json'
S, O, T = rapid.S, rapid.O, rapid.T
PARTNERS = {1189: rapid.B.S, 1251: mixed.S}
ROLES = ('prior', 'prepare', 'bridge')
DEPTH_CUE_Y = .24
MAX_LEAD = 4
BRIDGE = 3
RATE = .40


def optical_key(x):
    """Compare projected crossing geometry and speed without time-to-plane."""
    cue = audit.advance(x)
    return None if cue is None else cue[1:]


def choice(bank, x, radius):
    key = optical_key(x)
    if key is None:
        return None
    distance, donor = min((float(np.linalg.norm(np.asarray(key) - row['key'])), i)
                          for i, row in enumerate(bank))
    return dict(donor=donor, distance=distance, supported=distance <= radius)


def reference_nudge(command, ref, stride, lo, hi, target, weight=1.):
    """Move the next reachable reference toward the recorded early posture."""
    v = command.copy()
    endpoint = np.clip(ref + stride * v, lo, hi)
    goal = np.clip(target, lo[:5], hi[:5])
    rate = np.clip((goal - endpoint[:5]) / stride[:5], -RATE, RATE)
    v[:5] = np.clip(v[:5] + weight * rate, -.8, .8)
    return v


def example(row):
    pt = audit.point(row['source'], row['point'])
    w = pt['windows'][row['leg']]
    offset = rapid.onset(w, DEPTH_CUE_Y)
    if not offset or len(w['ticks']) <= BRIDGE:
        return None
    key = optical_key(w['pre'][offset]['x'])
    if key is None:
        return None
    return dict(launch=row['launch'], fingerprint=row['fingerprint'], source=row['source'],
                point=row['point'], leg=row['leg'], key=key, target=w['ticks'][BRIDGE]['ref'][:5])


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(m.__file__) for m in (rapid, mixed, audit, T, T.Y, T.Y.J.G, O)]
    files += [Path(__file__), Path(O.A.roi.__file__), T.PLAN, S.C.NEAR.source.PLAN]
    pins = audit.archive.pins(files)
    prior, radius = audit.archive_rows(pins)
    specialist = audit.pitch_rows(pins)
    panels = {n: audit.targets(n, pins) for n in PARTNERS}
    all_targets = [r for panel in panels.values() for r in panel]
    origins = {r['launch'] for r in prior}
    fingerprints = {r['fingerprint'] for r in prior}
    earlier = prior + [r for r in specialist if r['launch'] not in origins and
                       r['fingerprint'] not in fingerprints]
    donors = [v for r in earlier if r['paid'] and r['leg'] and
              all(audit.disjoint(r, t) for t in all_targets) and (v := example(r)) is not None]
    assert donors
    panel_rows = []
    for row in all_targets:
        pt = audit.point(row['source'], row['point'])
        w = pt['windows'][row['leg']]
        offset = rapid.onset(w, DEPTH_CUE_Y)
        selected = choice(donors, w['pre'][offset]['x'], radius) if offset else None
        panel_rows.append(dict(panel=row['panel'], start=row['start'], source=row['source'],
                               point=row['point'], leg=row['leg'], launch=row['launch'],
                               fingerprint=row['fingerprint'], offset=offset, selected=selected,
                               paid=row['paid'], fast_deep=audit.fast_deep(row), projected_low=bool(audit.low(row))))
    _write(PLAN, dict(pins=pins, rows=panel_rows, donors=donors, radius=radius, roles=ROLES,
        method='Use only earlier legal continuing practice from TT1155 and distinct-launch '
        'TT1211 specialist examples. Exclude every launch and fingerprint in either target panel. '
        'Catch the TT1210 early public descending-flight cue at .24 m. Match one successful '
        'reference at +3 by five TT1132 crossing geometry and velocity components. Keep optical '
        'radius 1.25157. Bias ordinary recovery toward that reference, at most .40 signed rate '
        'for each of five motor axes over at most four controls before normal swing onset. '
        'Bridge keeps the same preparation and tapers over the first three incumbent commands. '
        'The player recomputes camera, posture, reference and movement at every control. '
        'All TT1189 and TT1251 continuing deliveries remain in the report. Score isolated awards. '
        'Reissue signed native tape on every active case and require identical original awards.',
        gate='For a larger historical test, require at least two net saves, at most one spoil '
        'for prepare, and at least one saved response on each panel.'))
    for panel in PARTNERS:
        rows = [r for r in panel_rows if r['panel'] == panel]
        print(panel, len(rows), sum(bool(r['selected']) for r in rows),
              sum(bool(r['selected'] and r['selected']['supported']) for r in rows), flush=True)


def live(a, model, game, case, plan, role):
    pt = game['points'][case['point']]
    k = case['leg']
    w = pt['windows'][k]
    mem = T.Memory('carry', game['start'])
    for earlier in game['points'][:case['point']]:
        for c in earlier['credit']:
            mem.update(c['eligibility'], c['legal'])
    player = T.Y.Player(model, mem)
    wide, rig, stride, lo, hi = S.M.WORLD[0][1]
    a.launch(pt['shot'], card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    camera = O.A.roi.observer(rig, a.control_dt, False, wide)
    ref = np.asarray(_read(S.C.NEAR.source.PLAN)['ready'])
    expected = O.A.receipts.arrival(pt['events'], pt['placements']['delivered'][k])
    before = None
    tape, observed, changes = [], [], []
    introduced = None
    for t in range(w['t'] + 150):
        q = a.joints.copy()
        _, x, *_ = camera.step(t, wide, q)
        u = player.command(x, q, ref, stride, lo, hi)
        if before is None and len(player.windows) == k and player.active is None and rapid.trigger(x, DEPTH_CUE_Y):
            selected = choice(plan['donors'], x, plan['radius'])
            assert selected == case['selected'] and selected['supported']
            goal = plan['donors'][selected['donor']]['target']
            before, first = O.save(a), t
            assert t == w['t'] + case['offset']
        if before is not None:
            packet = dict(x=None if x is None else x.tolist(), q=q.tolist(), ref=ref.tolist())
            age = None if len(player.windows) == k else t - player.windows[k]['t']
            if age == 0:
                assert player.windows[k]['t'] == w['t'] and digest_json(mem.state()) == w['memory']
                introduced = packet
            weight = 0.
            if role != 'prior' and age is None and t - first < MAX_LEAD:
                weight = 1.
            elif role == 'bridge' and age is not None and 0 <= age < BRIDGE:
                weight = (BRIDGE - age) / (BRIDGE + 1)
            v = u if weight == 0. else reference_nudge(u, ref, stride, lo, hi, goal, weight)
            if not np.array_equal(u, v):
                changes.append(t - w['t'])
            tape.append(v.tolist())
            observed.append(dict(**packet, age=age, incumbent=u.tolist(), weight=weight))
        else:
            v = u
        if before is None or role == 'prior':
            assert v.tolist() == pt['actions'][t], (case['panel'], case['start'], k, t, w['t'])
        end, cap, info = O.advance(a, v)
        assert not cap
        ref = np.clip(ref + stride * v, lo, hi)
        sides = [int(e['side']) for e in info['events'] if e['kind'] == 'legal_return']
        player.hear(sides)
        if before is not None and (end or 1 in sides):
            break
        assert not end
    assert introduced is not None and before is not None
    offers = O.rally_outcomes(a.events)
    assert len(offers) == k+1 and offers[-1]['reward'] is not None
    outcome = (offers[-1]['legal'], len(tape), digest_json(a.events))
    witness = O.branch(dict(leg=k, arrival=expected), before, np.asarray(tape))
    assert outcome == (witness['legal'], witness['ticks'], witness['events'])
    if role == 'prior':
        assert witness['legal'] == case['paid']
        assert introduced == w['ticks'][0]
    return dict(verified=witness, history=observed, first=first, tape=tape, changes=changes,
                onset=introduced)


def counts(group, role):
    return dict(total=len(group), legal=sum(r['awards'][role] for r in group),
                active=sum(r['active'] for r in group),
                saves=sum(r['awards'][role] and not r['paid'] for r in group),
                spoils=sum(r['paid'] and not r['awards'][role] for r in group))


def run(core):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    fingerprint = _hash(PLAN)
    S.C.worker([core])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    model = T.motor('prior')
    start = process_time()
    completed = []
    for i, case in enumerate(p['rows']):
        active = bool(case['selected'] and case['selected']['supported'])
        row = dict(case, active=active, awards=dict.fromkeys(ROLES, case['paid']))
        if active:
            path = ROOT/f'case-{i:02}.json.gz'
            if not path.exists():
                game = _read(Path(case['source']))
                trials = {}
                for name in ROLES:
                    with T.course(a), PARTNERS[case['panel']].enabled(a), S.C.NEAR.local.partner.enabled([]):
                        trials[name] = live(a, model, game, case, p, name)
                _write(path, dict(protocol=fingerprint, case=case, trials=trials))
            data = _read(path)
            assert data['protocol'] == fingerprint and data['case'] == case
            assert data['trials']['prior']['verified']['legal'] == case['paid']
            row.update(awards={name: b['verified']['legal'] for name, b in data['trials'].items()},
                       changed={name: b['changes'] for name, b in data['trials'].items()},
                       witness=str(path), digest=_hash(path))
            print(i, case['panel'], row['awards'], round(process_time()-start, 1), flush=True)
        completed.append(row)
    stats = {}
    for label, group in [('all', completed), *((str(n), [r for r in completed if r['panel'] == n])
                                               for n in PARTNERS)]:
        stats[label] = dict(
            all={role: counts(group, role) for role in ROLES},
            fast_deep={role: counts([r for r in group if r['fast_deep']], role) for role in ROLES},
            fast_deep_low={role: counts([r for r in group if r['fast_deep'] and r['projected_low']], role)
                           for role in ROLES})
    _write(ROOT/'summary.json', dict(protocol=fingerprint, rows=completed, stats=stats,
        donors=len(p['donors']), launches=len({r['launch'] for r in p['donors']}),
        cpu=process_time()-start))
    print(stats['all'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('design', 'run'))
    parser.add_argument('--core', type=int, default=2)
    args = parser.parse_args()
    design() if args.stage == 'design' else run(args.core)
