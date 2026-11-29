"""Four public optical inputs, one nominal model, identical paid continuations.

No actual plant is stepped and no reward/native state fits a parameter. Body
state is reconstructed from the retained actual own encoders and references.
Referee annotations only assign evaluation windows/outcomes after prediction.
"""
import argparse
from pathlib import Path
from time import monotonic, process_time
from types import SimpleNamespace

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt37_optical_clinic import OpticalClinic
from .tt75_dense_fit import DenseFlight
from . import tt38_joint_mpc as mpc

ROOT = Path('artifacts/tt75/forward-only')
SOURCE = ROOT/'fresh-dense-screen8.json.gz'
PLAN = ROOT/'factorial.protocol.json'
OUT = ROOT/'factorial.json'
HORIZONS = (1, 2, 4, 8, 16, 32)
FRAMES = mpc.HORIZON + mpc.TAIL
MODES = ('original_pv_zero', 'dense_pv_zero', 'original_pv_dense_spin', 'dense_pv_dense_spin')


class Flight:
    bounced = True

    def __init__(self, now, pv):
        self.time, self.pv = now, pv

    def advance(self, now):
        if abs(now-self.time) > 1.e-8:
            raise ValueError('This snapshot is only a current-state model input')
        return self.pv[:3], self.pv[3:]


def freeze():
    files = [SOURCE, Path(__file__), Path('scripts/experimental/tt75_dense_fit.py'),
        Path('scripts/experimental/tt39_spin.py'), Path('scripts/experimental/tt37_optical_clinic.py'),
        Path('scripts/experimental/tt29_rally_rollout.cpp'), Path('artifacts/tt37/rebound.npz')]
    plan = dict(schema='tt75_factorial_public_optics_v1',
        sources={str(p): _hash(p) for p in files},
        settings=_read(ROOT/'fresh-dense.protocol.json')['settings'], modes=MODES,
        selection='All eight immutable screen games. First actual search per actual incoming offer with supported dense and originalPV, oldvz>.55, before actual near contact. Old positivevz guarantees the ordinary observed-rebound flag. No success/failure or low-height selection. Unsupported offers counted. Referee times only assign evaluation windows; never initialize model state.',
        transition='Identical independently constructed OpticalClinic body from actual own encoder/reference history; all four share body, observed rebound, actual issued continuation, ordinary80-frame horizon/cutoff21frames. No new search, action optimization or plant steps.',
        evaluation='Delayed public RGB positions at1,2,4,8,16,32controlticks; closest observed RGB immediately before actual own contact or at optical reception plane for misses. Actual legal-return labels read only after predictions. Current p/v/spin factorial, no fitted correction or deployed policy.')
    if PLAN.exists() and _read(PLAN) != _read_dict(plan):
        raise ValueError('Do not alter the frozen factorial audit')
    _write(PLAN, plan)


def _read_dict(data):
    import json
    return json.loads(json.dumps(data))


def run():
    plan = _read(PLAN)
    if any(_hash(Path(p)) != h for p, h in plan['sources'].items()):
        raise ValueError('Changed factorial audit source')
    if OUT.exists():
        raise ValueError('Do not overwrite a completed factorial audit')
    begun, cpu = monotonic(), process_time()
    data = _read(SOURCE)
    rows, missing = [], []
    paid_reconstructed = 0
    for game, (card, row) in enumerate(zip(data['cards'], data['rows'])):
        obs = row['forward_observer']
        notes = obs['decisions']
        references = np.array([n['reference'] for n in notes])
        points = obs['public_points']
        targets = {round(p['time']*120): np.asarray(p['point']) for p in points if p['point'] is not None}
        searches = {s['tick'] for s in row['searches']}
        flight = DenseFlight(1/120, plan['settings'])
        index = 0
        engine = OpticalClinic(body=True)
        chosen = set()
        try:
            axes = engine.actuators
            stride = engine.twin._joint_increments[axes] * engine.predict.micro
            final = np.clip(references[-1] + stride*np.asarray(row['actions'][-1]),
                engine.twin._joint_low[axes], engine.twin._joint_high[axes])
            references = np.vstack((references, final))
            deliveries = row['placements']['delivered']
            for note in notes:
                tick = note['tick']; now = tick/60
                while index < len(points) and points[index]['time'] <= now+1.e-9:
                    point = points[index]['point']
                    flight.ingest(points[index]['time'], None if point is None else np.asarray(point))
                    index += 1
                fit = flight.fit(now)
                old = None if note['prior'] is None else np.asarray(note['prior'])
                tracker = SimpleNamespace(latest=None if old is None else Flight(now, old),
                    filter=SimpleNamespace(rotation=lambda when: np.zeros(3)))
                q, ref = np.asarray(note['encoders']), np.asarray(note['reference'])
                engine.observe(tick, tracker, q, ref)
                paid_reconstructed += 1
                if tick not in searches or old is None or old[5] <= .55 or note['forward_source'] != 'upgraded':
                    continue
                if fit is None or not np.allclose(fit[0][0], note['belief'], atol=1.e-12, rtol=0):
                    raise ValueError('Cached public points did not reconstruct the original causal fit')
                # Annotations below only select/label this already recorded
                # decision; neither physical state nor referee flags enter it.
                eligible = [d for d in deliveries if d['far_contact']['time'] <= now
                    and (d['near_contact'] is None or now < d['near_contact']['time'])]
                if not eligible:
                    continue
                delivery = eligible[-1]; leg = delivery['leg']
                if leg in chosen:
                    continue
                chosen.add(leg)
                new, spin = fit[0]
                futures = references[tick+1:tick+1+FRAMES]
                goals = np.pad(futures, ((0, FRAMES-len(futures)), (0, 0)), mode='edge')[None]
                predictions = {}
                contact = delivery['near_contact']
                if contact is not None:
                    end = contact['time']
                    candidates = [(k, p) for k, p in targets.items() if now < k/120 <= end and end-k/120 <= .025]
                    reception = max(candidates, key=lambda p:p[0]) if candidates else None
                else:
                    candidates = [(k, p) for k, p in targets.items() if now < k/120 < now+(FRAMES-1)/60 and p[1] < -.49]
                    reception = min(candidates, key=lambda p:abs(p[1][1]+1.53)) if candidates else None
                for name, pv, omega in zip(MODES, (old, new, old, new), (np.zeros(3), np.zeros(3), spin, spin)):
                    current = Flight(now, pv)
                    engine.latest = current
                    engine.tracker = SimpleNamespace(latest=current,
                        filter=SimpleNamespace(rotation=lambda when, w=omega:w))
                    engine.bounced = True
                    engine.sync()
                    trace = np.full((1, FRAMES, 17), np.nan)
                    feedback = np.zeros((1, 9))
                    _, score = engine.predict.trajectories(goals, mpc.AIM, mpc.HORIZON*mpc.DT,
                        traces=trace, feedback=feedback)
                    errors = []
                    for h in HORIZONS:
                        target = targets.get(2*(tick+h))
                        estimate = trace[0, h, :3]
                        errors.append(None if target is None or not np.isfinite(estimate).all()
                            else (estimate-target).tolist())
                    reception_error = None
                    if reception is not None:
                        k, target = reception
                        at = (k/120-now)*60; lo = int(np.floor(at)); fraction = at-lo
                        if 0 <= lo < FRAMES-1:
                            estimate = (1-fraction)*trace[0, lo, :3] + fraction*trace[0, lo+1, :3]
                            if np.isfinite(estimate).all():reception_error = (estimate-target).tolist()
                    predictions[name] = dict(legal=bool(np.isfinite(score[0, 0])),
                        separation=bool(feedback[0, 1]>.5), nearest=float(feedback[0, 0]),
                        errors_xyz_m=errors, reception_error_xyz_m=reception_error)
                rows.append(dict(game=game, release=card['id'], leg=leg, tick=tick,
                    original_pv=old.tolist(), dense_pv=new.tolist(), dense_spin=spin.tolist(),
                    reception_label_time=None if reception is None else reception[0]/120,
                    actual_landed=bool(delivery['near_landed']), modes=predictions))
            missing.extend(dict(game=game, release=card['id'], leg=d['leg'], actual_landed=bool(d['near_landed']))
                for d in deliveries if d['leg'] not in chosen)
        finally:
            engine.twin.close()
        _write(OUT, dict(schema=plan['schema'], protocol_sha256=_hash(PLAN), rows=rows,
            unsupported_offers=missing, complete=False, actual_plant_steps=0))
        print(game, card['id'], 'windows', len(chosen), flush=True)
    summary = {}
    for mode in MODES:
        values = [r['modes'][mode] for r in rows]
        truth = np.array([r['actual_landed'] for r in rows]); predicted = np.array([v['legal'] for v in values])
        summary[mode] = dict(true_positive=int((truth & predicted).sum()),
            true_negative=int((~truth & ~predicted).sum()), false_positive=int((~truth & predicted).sum()),
            false_negative=int((truth & ~predicted).sum()),
            reception_samples=sum(v['reception_error_xyz_m'] is not None for v in values),
            reception_mean_abs_xyz_mm=(1000*np.mean([np.abs(v['reception_error_xyz_m']) for v in values
                if v['reception_error_xyz_m'] is not None], axis=0)).tolist())
    result = dict(schema=plan['schema'], protocol_sha256=_hash(PLAN), rows=rows,
        unsupported_offers=missing, complete=True, actual_plant_steps=0,
        nominal_body_control_steps=paid_reconstructed, nominal_continuation_calls=4*len(rows),
        cpu_seconds=process_time()-cpu, wall_seconds=monotonic()-begun, summary=summary)
    _write(OUT, result)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'run'))
    args = parser.parse_args()
    freeze() if args.mode == 'plan' else run()
