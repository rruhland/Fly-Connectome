"""Calibrate an issued motor tape's physical departure, not its eventual reward."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import tt55_paired_afterstate as paired
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt42_private_init import PrivateInit
from .tt54_training_speedups import enabled

ROOT = Path('artifacts/tt133_departure_calibration')
PLAN = ROOT / 'protocol.json'
MP = paired.mpc
TAPE_TICKS = 34
ROLLOUT_TICKS = 82
CUTOFF = .55
# First screen repeatability against optical perturbations used before TT133.
JITTER = ((0., 0., 0.), (.004, -.003, .018), (-.003, .003, -.014))
# Material action contrasts, not outcome-aligned cutoffs.
NAMES = ('landing_x_m', 'landing_y_m', 'separate_vx_m_s', 'separate_vy_m_s', 'separate_vz_m_s')
MATERIAL = np.array([.05, .10, .20, .35, .30])


def plan():
    if PLAN.exists():
        raise FileExistsError('The plan is already frozen')
    p = _read(paired.PLAN)
    paths = [paired.PLAN, paired.course.OPTIC, *paired.OUT.values(), *map(Path, p['files'])]
    _write(PLAN, dict(
        source='All 32 untouched TT55 training pairs and 17 untouched TT55 held pairs. Each archived pair has a same-event prefix and two physically achieved legal departures.',
        procedure='One causal stereo and encoder history through the first distinct command decision. Known subsequent archive requests are proposals, not available actions in live play. Simulate their rate-limited absolute joint references without following any actual outcome. Evaluator-only physical initialization is never a fitted feature. No future samples enter the optical model. Original TT55 future physical outcomes are used only for separate interpretation and only after fitting on physical departure.',
        offsets=JITTER, cutoffs=dict(issued_ticks=TAPE_TICKS, span=ROLLOUT_TICKS, deadline_s=CUTOFF),
        material=dict(zip(NAMES, MATERIAL.tolist(), strict=True)),
        promotion='No live selection merely from reconstructing old paid tapes. Continue to independent generated proposals only if the material paired optical contrast improves beyond raw nominal on held releases without reduced coverage, and actual same-draw utility can be detected without the achieved departure.',
        hashes={str(p):_hash(p) for p in paths},
        train=[r['id'] for r in p['train']], held=[r['id'] for r in p['held']],
    ))


def finite_list(values):
    return [None if not np.isfinite(v) else float(v) for v in values]


def proposed_reference(controls, tick, reference, stride, lo, hi):
    state = reference.copy()
    out = []
    for u in controls[tick:tick+TAPE_TICKS]:
        if np.max(np.abs(u)) > .8 + 1e-10:
            raise ValueError('A proposed command exceeds the stock slew limit')
        state = np.clip(state + np.asarray(u) * stride, lo, hi)
        out.append(state.copy())
    if not out:
        raise ValueError('Empty native tape')
    return MP.tail(np.stack(out), ROLLOUT_TICKS)


def pack_prediction(score, fb, hit, trace, *, discrepancy):
    legal = bool(np.isfinite(score[0]))
    touched = bool(fb[1])
    qdot = np.full(5, np.nan)
    if np.isfinite(hit[0]):
        k = int(np.floor(hit[0] / MP.DT + 1e-9))
        if 1 <= k < len(trace):
            # Encoder trajectory derivative from the hypothetical body, at the nearest/first-contact frame.
            qdot = (trace[k,6:11] - trace[k-1,6:11]) / MP.DT
    if legal:
        landing_tick = max(0, int(np.floor(score[2] / MP.DT)))
    else:
        landing_tick = None
    # Predicted postbounce flight state for a separate *fixed* partner model.
    # This is virtual ball history, never the observed actual departure.
    flight = None
    if landing_tick is not None:
        f = trace[landing_tick:min(len(trace), landing_tick+8), :6]
        valid = np.flatnonzero(np.isfinite(f).all(axis=1) & (f[:,1] > 0.) & (f[:,4] > .2) & (f[:,5] > .5))
        if len(valid):
            flight = finite_list(f[valid[0]])
    near = fb[0]
    # If a virtual strike separates but misses its virtual landing, an explicit
    # gravity-only extrapolation is a diagnostic weak prior, never a legal hit.
    landing = score[3:5].copy()
    if touched and not legal:
        p, v = fb[5:8], fb[2:5]
        if v[1] > .3 and v[2] > 0.:
            end = .9 * (v[2]+np.sqrt(max(0.,v[2]**2 + 19.62*(p[2]-.78)))) / 9.81
            landing = p[:2] + v[:2]*end
    return dict(legal=legal, separated=touched, departure=finite_list(np.r_[landing if legal or touched else [np.nan]*2,
                                                                            fb[2:5] if touched else [np.nan]*3]),
                near_face=finite_list(hit), near_joint_rate=finite_list(qdot), min_separation_m=float(near),
                virtual_contact_radius_m=float(fb[8]) if touched else None,
                virtual_separation_xyz=finite_list(fb[5:8]) if touched else None,
                virtual_far_bounce=flight, planned_cost=float(MP.cost(score[None,:],fb[None,:])[0][0]),
                rate_error=float(discrepancy))


def simulate(engine, goals, reference, stride, offsets):
    if not engine.sync():
        return [None for _ in offsets]
    twin = engine.twin
    p, v = twin.ball.copy(), twin.velocity.copy()
    n = len(goals)
    results = []
    try:
        for dy,dz,dvy in offsets:
            twin.ball[:] = p + [0., dy, dz]
            twin.velocity[:] = v + [0., dvy, 0.]
            trace = np.full((n, ROLLOUT_TICKS, 17), np.nan)
            near = np.empty((n,19))
            fb = np.empty((n,9))
            rates, scores = engine.predict.trajectories(goals, MP.AIM, CUTOFF, feedback=fb, traces=trace, approaches=near)
            expected = np.diff(np.concatenate([np.broadcast_to(reference, (n,1,len(reference))),goals],axis=1),axis=1) / stride
            results.append([pack_prediction(s, f, h, x, discrepancy=np.max(np.abs(e[:TAPE_TICKS]-u[:TAPE_TICKS])))
                            for s,f,h,x,e,u in zip(scores,fb,near,trace,expected,rates,strict=True)])
    finally:
        twin.ball[:] = p
        twin.velocity[:] = v
    return results


def actual_target(arm):
    return arm['landing']['ball'][:2] + arm['depart']['velocity']


def collect_pair(arena, engine, exact, resources, pair, sources):
    image,rig,stride,lo,hi = resources
    src = [sources[a['path']]['rows'][a['row']] for a in pair['arms']]
    u0 = src[0]['actions']; tick = pair['fork']; card = pair['card']
    if u0[:tick] != src[1]['actions'][:tick] or u0[tick] == src[1]['actions'][tick]:
        raise ValueError('Not an exact same-command incoming pair')
    arena.launch(src[0]['shot'],card=card); arena.partner.reset(seed=card['seed'])
    eye = MP.Vision(rig, arena.control_dt, raw=True)
    eye.eye = MP.LearnedOptics(eye.eye, paired.course.OPTIC)
    reference = np.array(pair['ready']); engine.bounced = exact.bounced = False
    # Separate bodies, both driven only by actual issued references up to this common clock.
    for t in range(tick+1):
        q = arena.joints.copy()
        x = MP.observed(eye,t,image.capture() if t%2==0 else None,q)
        engine.observe(t,eye.eye,q,reference.copy()); exact.observe(t,eye.eye,q,reference.copy())
        if t < tick:
            u = u0[t]
            arena.exchange(u,MP.FAR_COMMAND)
            reference = np.clip(reference + stride*np.asarray(u),lo,hi)
    events = [e for e in src[0]['events'] if e['time'] <= arena.data.time+1e-8]
    if digest_json(events) != digest_json(arena.events):
        raise ValueError(f'Physical prefix not reproduced for {pair["id"]}')
    if not np.allclose(reference, arena.data.ctrl[arena._arm_ids[1][2]],rtol=0.,atol=1e-9):
        raise ValueError('Encoder reference is not the actually issued queue')
    g = np.stack([proposed_reference(r['actions'],tick,reference,stride,lo,hi) for r in src])
    public = simulate(engine,g,reference,stride,JITTER)
    truth = simulate(exact,g,reference,stride,[(0.,0.,0.)])[0]
    return dict(id=pair['id'],pair_index=pair['pair_index'],tick=tick, prefix_sha256=digest_json(events),
                sensed=dict(flight=None if x is None else x.tolist(), q=q.tolist(), reference=reference.tolist(),
                            optical_age_s=None if eye.eye.latest is None else tick*MP.DT-eye.eye.latest.time),
                raw=public[0], jitters=public[1:], exact_ceiling=truth,
                evaluator_optical_error=exact.records[-1] if exact.records else None,
                actual=[actual_target(a) for a in pair['arms']])


def collect(cohort, limit=None):
    d = _read(PLAN)
    for p,h in d['hashes'].items():
        if _hash(Path(p)) != h:
            raise ValueError(f'Pinned evidence changed: {p}')
    pairs = _read(paired.PLAN)[cohort]
    outpath = ROOT/f'{cohort}-forecasts.json.gz'
    tape = _read(outpath) if outpath.exists() else dict(plan=_hash(PLAN), rows=[], complete=False)
    if tape['plan'] != _hash(PLAN) or [r['id'] for r in tape['rows']] != d[cohort][:len(tape['rows'])]:
        raise ValueError('Cannot resume on a different ordered evidence docket')
    if tape['complete']:
        return
    docs = {}
    with enabled(cameras=True,opponent=False), MP.centered(pairs[0]['ready']):
        arena = MP.arena(); resources = MP.resources(arena)
        eye = MP.OpticalClinic(body=True); exact = PrivateInit(arena, 'all', body=True)
        try:
            for p in pairs[len(tape['rows']):limit]:
                if p['ready'] != pairs[0]['ready']:
                    raise ValueError('Not the pinned centered body')
                for a in p['arms']:
                    path = a['path']
                    if path not in docs:
                        docs[path] = _read(Path(path))
                exact.records.clear()
                start = perf_counter()
                row = collect_pair(arena,eye,exact,resources,p,docs)
                tape['rows'].append(row); tape['complete'] = len(tape['rows']) == len(pairs)
                _write(outpath,tape)
                print(cohort,len(tape['rows']),p['id'],
                      [(x['legal'],x['separated']) for x in row['raw'] or []],
                      [(x['legal'],x['separated']) for x in row['exact_ceiling'] or []],round(perf_counter()-start,2),flush=True)
        finally:
            resources[0].close(); eye.twin.close(); exact.twin.close(); arena.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','train','held'))
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    plan() if args.stage == 'plan' else collect(args.stage,args.limit)


if __name__ == '__main__':
    main()
