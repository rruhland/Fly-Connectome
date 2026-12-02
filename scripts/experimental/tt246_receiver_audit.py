"""Exact stock tape replay with a separate public RGB/encoder receiver audit."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt243_full_table as deck
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit as native_score
from .tt31_ready import centered
from .tt33_joint import FAR_COMMAND, Vision, resources
from .tt37_joint_capture import observed
from .tt37_visual_inertia import LearnedOptics
from .tt4_transfer_trial import _hash, _read, _write
from .tt244_fixed_stock_reach import StockReach

ROOT = Path('artifacts/tt246_receiver_audit')
LONG = Path('artifacts/tt216_long_online_course/live.json.gz')


def stock_gate(x):
    """The base elastic actor's optical eligibility before the five-tick clock."""
    if x is None:
        return 'optics_unavailable'
    if x[4] >= -.9:
        return 'not_fast_incoming'
    if x[1] >= -.49:
        return 'too_short'
    if x[1] <= -1.62:
        return 'too_deep'
    if x[2] <= .77:
        return 'too_low'
    return 'eligible'


def reach_window(path, reach):
    native = np.asarray(path)
    xyz = native[:, 1:4]
    pad = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).max(initial=0.) / 2)
    gap = np.maximum(reach.generous_gap(xyz, pad), reach.swept_gap(xyz, pad))
    inside = np.flatnonzero(gap <= 0.)
    where = (native[inside[0]], native[inside[-1]]) if len(inside) else None
    return float(gap.min()), where


def receipt(entry, path, public, notes, reach):
    leg = entry['leg']
    b = entry['near_bounce']
    far = entry['far_contact']
    gap, window = reach_window(path, reach)
    observed_incoming = {tick: x for tick, x in public.items() if x is not None and x[4] < -.9}
    eligible = [tick for tick, x in public.items() if stock_gate(x) == 'eligible']
    candidate = [p for p in notes if p['tick'] in public]
    result = dict(leg=leg, bounce=b['location'], reached=entry['near_contact'] is not None,
                  paid=entry['near_landed'], exclusion_gap_m=gap,
                  eligibility_frames=dict(Counter(stock_gate(x) for x in public.values())),
                  far_contact_s=far['time'], bounce_s=b['time'],
                  first_optical_inbound_tick=min(observed_incoming, default=None),
                  first_gate_tick=min(eligible, default=None),
                  last_gate_tick=max(eligible, default=None),
                  first_search_tick=candidate[0]['tick'] if candidate else None,
                  searched=len(candidate), best_approach_m=min((p['best_separation_m'] for p in candidate), default=None),
                  trials_contact=sum(p['contact_trials'] for p in candidate),
                  trials_legal=sum(p['legal_trials'] for p in candidate))
    if window is not None:
        before = {tick: x for tick, x in public.items() if 0 <= window[0][0] - tick / 60 <= .35}
        in_window = dict(Counter(stock_gate(x) for tick, x in public.items()
                                 if window[0][0] <= tick / 60 <= window[1][0]))
        preparation = dict(Counter(stock_gate(x) for x in before.values()))
        first, last = window
        top = [tick for tick, x in public.items() if stock_gate(x) == 'eligible' and tick / 60 <= last[0]]
        result.update(first_outer_candidate=first.tolist(), last_outer_candidate=last.tolist(),
                      prep_gate=preparation, in_window_gate=in_window,
                      any_gate_before_end_of_outer_window=bool(top),
                      first_gate_s_before_window=float(first[0] - top[0] / 60) if top else None,
                      no_search_before_end_of_outer_window=not any(p['tick'] / 60 <= last[0] for p in candidate),
                      outer_paths_straddle_depth_cutoff=bool(first[2] < -1.82 < last[2] or last[2] < -1.82 < first[2]),
                      outer_paths_only_beyond_depth_cutoff=bool(max(first[2], last[2]) < -1.82))
    return result


def replay(a, renderer, rig, limits, card, row, *, opening_only=False):
    a.launch(row['shot'], card=card)
    a.partner.reset(seed=card['seed'])
    eye = Vision(rig, a.control_dt, raw=True)
    eye.eye = LearnedOptics(eye.eye, deck.prior.course.OPTIC)
    deliveries = row['placements']['delivered'][:1] if opening_only else row['placements']['delivered']
    # Referee records select audit intervals after collection. Neither geometry nor private
    # events enter the optical tracker. The original actor is never re-invoked on replay.
    intervals = [(r['far_contact']['time'], (r['near_contact'] or row['events'][-1])['time']) for r in deliveries]
    traces = [dict() for _ in intervals]
    paths = {}
    native_contacts = a._contacts

    def capture(incoming):
        before = a._last_hitter == -1 and a._received_bounce
        ordinal = a.rival_returns
        native_contacts(incoming)
        after = a._last_hitter == -1 and a._received_bounce
        if before or after:
            number = ordinal if before else a.rival_returns
            if number <= len(deliveries):
                paths.setdefault(number, []).append([float(a.data.time), *a.ball.tolist()])

    stop_optics = max((end for _, end in intervals), default=-1.)
    with patch.object(a, '_contacts', capture):
        for tick, command in enumerate(row['actions']):
            now = tick * a.control_dt
            if now <= stop_optics:
                q = a.joints
                x = observed(eye, tick, renderer.capture() if tick % 2 == 0 else None, q)
                for (start, end), trace in zip(intervals, traces, strict=True):
                    if start < now <= end:
                        trace[tick] = x
            a.exchange(command, FAR_COMMAND)

    expected = digest_json(row['events'])
    if digest_json(a.events) != expected or digest_json(a.point_placements()) != digest_json(row['placements']):
        raise ValueError(f'Referee or placement trajectory diverged for release {card["id"]}')
    result = []
    for e, public in zip(deliveries, traces, strict=True):
        path = paths[e['leg'] + 1]
        np.testing.assert_allclose(path[0], [e['near_bounce']['time'], *e['near_bounce']['ball']], atol=1e-8, rtol=0.)
        result.append(receipt(e, path, public, row.get('searches', []), limits))
    return dict(card=card, own=row['score']['learner'], rival=row['score']['opponent'],
                event_sha256=expected, arrivals=result)


def summarize(games):
    cases = [v for game in games for v in game['arrivals']]
    inside = [v for v in cases if v['exclusion_gap_m'] <= 0.]
    missed = [v for v in inside if not v['paid']]
    return dict(games=len(games), delivered=len(cases), outside=len(cases) - len(inside),
                not_excluded=len(inside), paid=sum(v['paid'] for v in cases),
                missed_not_excluded=len(missed),
                missed_not_excluded_without_optical_gate=sum(not v['any_gate_before_end_of_outer_window'] for v in missed),
                missed_not_excluded_without_search=sum(v['no_search_before_end_of_outer_window'] for v in missed),
                missed_not_excluded_without_nominal_contact=sum(not v['trials_contact'] for v in missed),
                missed_not_excluded_without_nominal_legal=sum(not v['trials_legal'] for v in missed),
                only_beyond_rollout_receiver_depth=sum(v['outer_paths_only_beyond_depth_cutoff'] for v in inside))


def historical(output=None):
    """Count actual paid strikes in the complete TT216 course, not rollouts or attempts."""
    d = _read(LONG)
    if len(d['rows']) != len(d['cards']) or len(d['rows']) != 216:
        raise ValueError('TT216 live course is not complete')
    hits = []
    for row in d['rows']:
        score = native_score(row['events'], opening_side=1)
        if score != row['score']:
            raise ValueError('Historical referee score mismatch')
        hits.extend(s['contact_xyz'] for s in score['shots'] if s['side'] == 1)
    points = np.asarray(hits)
    dst = output or ROOT / 'tt216-contacts.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    stat = dict(source=str(LONG), source_sha256=_hash(LONG), games=len(d['rows']), return_contacts=len(points),
                min_m=points.min(axis=0).tolist(), max_m=points.max(axis=0).tolist(),
                dimensions=['lateral_x', 'longitudinal_y', 'vertical_z'],
                pct_1_50_99_m=np.percentile(points, [1, 50, 99], axis=0).tolist(),
                past_nominal_back_line=sum(int(x < -1.82) for x in points[:, 1]))
    _write(dst, stat)
    print('TT216 native paid-contact range', stat, flush=True)


def audit(name, output=None, limit=None):
    p = _read(deck.PLAN)
    location = LONG if name == 'long' else deck.ROOT / (name + '.json.gz')
    t = process_time()
    src = _read(location)
    full = name in ('full', 'stationary')
    cards = p['diagnostic'] if name == 'stationary' else src['cards']
    selected = list(zip(cards[:len(src['rows'])], src['rows'], strict=True))
    if limit is not None:
        selected = selected[:limit]
    games = []
    with centered(src['ready']), closing(deck.GAME_PROFILE['full' if full else 'reach']()) as a:
        renderer, rig, _, lower, upper = resources(a)
        axes = a._arm_ids[1][2]
        hard = a.model.jnt_range[a.model.actuator_trnid[axes, 0]]
        np.testing.assert_array_equal(np.c_[lower, upper], hard)
        with closing(renderer):
            limits = StockReach(a.model)
            for c, row in selected:
                games.append(replay(a, renderer, rig, limits, c, row, opening_only=name == 'long'))
    dst = output or ROOT / (name + '.json.gz')
    dst.parent.mkdir(parents=True, exist_ok=True)
    result = dict(source=str(location), source_sha256=_hash(location),
                  evidence='Exact recorded commands and native events. Only fixed stereo RGB and encoders enter the optical tracker. The separate geometric diagnostic relaxes hardware constraints, so not excluded is not proven reachable.',
                  opening_only=name == 'long', joint_ranges_rad=hard.tolist(),
                  audit_cpu_s=process_time() - t, summary=summarize(games), games=games)
    _write(dst, result)
    print(name, result['summary'], flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('name', choices=('full', 'reach', 'stationary', 'long-opening-optics', 'long'))
    p.add_argument('--limit', type=int)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.name == 'long':
        historical(a.output)
    else:
        audit('long' if a.name == 'long-opening-optics' else a.name, a.output, a.limit)
