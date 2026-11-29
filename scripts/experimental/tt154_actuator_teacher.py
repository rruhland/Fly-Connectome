"""Equal-budget attainable donor check with a single actuator authority change."""
import argparse
from math import ceil
from pathlib import Path
from time import process_time

import numpy as np
from scipy.stats import qmc

from . import tt154_actuator_curriculum as mech
from . import tt40_low_feasibility as native
from . import tt77_centered_impulse as quality
from .tt44_paired_credit import State

PLAN = mech.ROOT/'attainment.protocol.json'
OUT = mech.ROOT/'attainment.json.gz'
BATCH, ROUNDS, LIVE = 48, 3, 3


def seal():
    p, doc = mech.roster()
    case = p['cases']
    chosen = [next(r for r in case if pred(r)) for pred in (
        lambda r: r['group']=='low_touch' and r['x'] < -.07,
        lambda r: r['group']=='low_touch' and r['x'] > .07,
        lambda r: r['group']=='low_touch' and abs(r['x']) < .05,
        lambda r: r['group']=='low_miss' and abs(r['x']) < .025,
    )]
    files = (mech.PLAN, mech.SOURCE, Path(native.__file__), Path(quality.__file__),
             Path(mech.__file__), Path(mech.mpc.arena.__module__.replace('.', '/')+'.py'),
             Path(__file__), Path('scripts/experimental/tt29_rally_rollout.cpp'))
    result = dict(schema='tt154-equal-authority-attainment-v1', inputs={str(f):mech._hash(f) for f in files},
                  cases=chosen, limits=dict(model_per_factor=BATCH*ROUNDS, native_per_factor=LIVE, factor=mech.FACTOR),
                  gate='At least two release-distinct new paid and answered true-center-low physical contacts at '
                       '58 mm radius or inside, with face alignment >= .75, zero CAD penetration and legal unchanged '
                       'actual inbound contact+bounce, that the equally budgeted stock teacher did not obtain. '
                       'It only invites assistance annealing toward stock, never qualifies portable control.',
                  rule='Same actual stock prefix through far separation. Reuse existing high/low/drive positive and '
                       'negative face geometric seeds and issued reference search under native independent MuJoCo rollouts. '
                       'Both arms get identical completed first proposals, equal fixed round budget and the same seeded '
                       'motion perturbations adjusted by their own achieved predicted full impulse. Change only caps of '
                       'the five near positioning actuators in the assisted prediction and corresponding real plant '
                       'through near separation. Free geometry, truth, and next measured ball here are development '
                       'evaluator privileges, never deployment inputs. On each offer with any modeled inboard contact '
                       'or any modeled legal result in either branch, physically issue three distinct fixed motion '
                       'finalists each (even if the opposite did not predict a legal score). Verify every physically changed '
                       'substep by all stock CAD and the exact common far strike plus bounce. Stop paying additional '
                       'teacher trials absent the two-offer gate. No extrapolation from an assisted game.')
    if PLAN.exists() and mech._read(PLAN) != result:
        raise ValueError('Attainment docket changed')
    if not PLAN.exists():
        mech._write(PLAN, result)
    return result, doc


def proposals(a, probe, bases, seed, factor):
    if not bases:
        return [], []
    rng = np.random.default_rng(seed)
    faces = [[i for i, b in enumerate(bases) if b['face'] == s] for s in (-1, 1)]
    ids = np.zeros(BATCH,dtype=int)
    available = [z for z in faces if z]
    for j, pool in enumerate(available):
        ids[j::len(available)] = np.resize(pool,len(ids[j::len(available)]))
    v = qmc.Sobol(len(native.SIZES),scramble=True,seed=int(rng.integers(1,2**31))).random_base2(6)[:BATCH]
    v = (2*v-1)*native.SIZES*.82
    for j in range(len(ids)):
        if ids[j] not in ids[:j]:
            v[j] = 0.
    q, dq, time = (np.array([b[k] for b in bases]) for k in ('q','dq','time'))
    cutoff = float(time.max()+.130)
    frames = ceil((cutoff+.91)/a.control_dt)
    models, pool, records = [], [], []
    motors = probe.core.near_axes[:5]
    caps = probe.core.model.actuator_forcerange
    original = caps[motors].copy()
    try:
        caps[motors] = factor*original
        for stage in range(ROUNDS):
            goals = native.schedules(q[ids],dq[ids],time[ids],v,a.control_dt,frames)
            f = np.zeros((BATCH,9))
            rates, scores = probe.core.trajectories(goals,native.AIM,cutoff,feedback=f)
            loss, touched, _, legal, inside, _ = quality.feedback(scores, f)
            records.append(dict(round=stage,trials=BATCH,legal=int(legal.sum()),inside_legal=int(inside.sum()),
                                inside_contact=int((touched&(f[:,8]<=.058)).sum()),touched=int(touched.sum()),
                                closest_gap=float(f[:,0].min())))
            for j in np.argsort(loss)[:12]:
                k = ids[j]
                models.append(dict(loss=float(loss[j]), tactile=f[j].tolist(), model_legal=bool(legal[j]),
                                   model_inner=bool(touched[j] and f[j,8] <= .058), face=bases[k]['face'],
                                   at=float(time[k]), round=stage, rates=rates[j].tolist()))
                pool.append((float(loss[j]),int(k),v[j].copy()))
            elite = sorted(pool,key=lambda b:b[0])[:12]
            choose = rng.integers(len(elite),size=BATCH-len(elite))
            mean = np.array([b[2] for b in elite])
            slots = [b[1] for b in elite]
            ids = np.r_[slots,np.array(slots)[choose]]
            v = np.vstack([mean,mean[choose]+rng.normal(size=(len(choose),len(native.SIZES)))*native.SIZES*(.62-stage*.11)])
            v = np.clip(v,-2.75*native.SIZES,2.75*native.SIZES)
    finally:
        caps[motors] = original
    keep, used = [], []
    n = max(1,ceil(cutoff/a.control_dt))
    for v in sorted(models,key=lambda b:b['loss']):
        path = np.asarray(v['rates'])[:n]
        if any(np.sqrt(np.mean((path-u)**2)) < .035 for u in used):
            continue
        keep.append(v)
        used.append(path)
        if len(keep)==LIVE:
            break
    if len(keep)<LIVE:
        raise ValueError('Fixed shortlist lacks three distinguishable actual candidates')
    return records, keep


def physical(a, state, clearance, case, original_offer, fork, proposal, factor):
    state.restore(a)
    mech.guarded(a, clearance)
    checked = []
    act = []
    start = float(a.data.time)
    with mech.physical_contacts(a, checked), mech.monitor(a,fork,factor,start+1.) as (begin, _, crossings):
        begin()
        for k in range(177):
            u = proposal['rates'][k] if k < len(proposal['rates']) else [0.]*a.action_size
            _,_,done,cap,_ = a.exchange(u,mech.mpc.FAR_COMMAND)
            act.append(u)
            if done or cap or a.rival_returns >= case['leg']+2:
                break
    offers = a.point_placements()['delivered']
    target = offers[case['leg']]
    if any(mech.digest_json(target[k]) != mech.digest_json(original_offer[k]) for k in ('far_contact','near_bounce')):
        raise ValueError('Teacher changed the independent physical incoming ball')
    hit = next((c for c in checked if c['side']==1),None)
    clear = a.clearance_result()
    if clear['samples'] != round((a.data.time-start)/a.model.opt.timestep):
        raise ValueError('Skipped a solver sample in teacher clearance')
    first_plane = next((d for d in crossings if hit is None or d['time'] < hit['time_s']),None)
    inner = bool(hit and hit['radial_m']<=.058 and abs(hit['face_alignment']) >= .75)
    paid = bool(target['near_landed'])
    answered = bool(paid and len(offers)>case['leg']+1 and offers[case['leg']+1]['near_bounce'])
    return dict(factor=factor, suffix=act, events=a.events.copy(), placement=target, inner=inner, contact=hit,
                score=paid, answered=answered, clearance=clear, first_plane=first_plane,
                real_qualified=bool(inner and answered and not clear['penetration_samples']),
                proposal={k:v for k,v in proposal.items() if k!='rates'})


def run():
    m = mech._read(mech.OUT)
    if not m['complete'] or sum(max(r['stock']['last_120ms']['clipped_motoring_fraction'])>=.50
                               for r in m['rows'] if r['case']['group']=='low_touch') < 2:
        raise ValueError('No verified load-based reason to open the teacher comparison')
    p, doc = seal()
    book = mech._read(OUT) if OUT.exists() else dict(protocol_sha256=mech._hash(PLAN), rows=[], cpu_s=0.)
    if book['protocol_sha256'] != mech._hash(PLAN):
        raise ValueError('Teacher comparison snapshots diverged')
    cpu, prior = process_time(), book['cpu_s']
    with mech.enabled(), mech.mpc.centered(doc['ready']):
        a = mech.mpc.arena(width=64,height=48,detail='cad')
        try:
            guard = mech.GripClearance(a.model,stock=True)
            # The planner copies the original compiled robot. Only the
            # temporary nominal force caps in that copy change per branch.
            a.sample_clearance(False)
            probe = native.Probe(a)
            for case in p['cases'][len(book['rows']):]:
                source, c = doc['rows'][case['i']],doc['cards'][case['i']]
                receipt = next(r for r in m['rows'] if r['case']==case)
                measure = receipt['stock']['actual_plane'][0]['p']
                if abs(measure[0]) >= .1 or measure[2] >= 1.:
                    raise ValueError('Projected low center was not reproduced at the actual deep plane')
                fork = round(receipt['stock']['armed_at']/a.control_dt)
                a.sample_clearance(False)
                h = native.replay_prefix(a,source,c,fork)
                state = State(a)
                bases = probe.basis()
                arms = {}
                for mode, f in (('stock',1.),('assist',mech.FACTOR)):
                    trace, finalists = proposals(a,probe,bases,1540900+case['i'],f)
                    arms[mode] = dict(factor=f, simulation=trace, finalists=finalists)
                opening = any(s['inside_contact'] or s['legal'] for arm in arms.values() for s in arm['simulation'])
                for arm in arms.values():
                    target=source['placements']['delivered'][case['leg']]
                    arm['played']=[physical(a,state,guard,case,target,fork,z,arm['factor'])
                                  for z in arm.pop('finalists')] if opening else []
                    arm.pop('finalists',None)
                book['rows'].append(dict(case=case,prefix=h,cut=fork,original_actual_plane=measure,
                    kinematic_bases=len(bases), opened=opening, arms=arms))
                book.update(cpu_s=prior+process_time()-cpu,complete=len(book['rows'])==len(p['cases']))
                book['qualified_assist_only'] = [r['case']['release'] for r in book['rows'] if
                        any(z['real_qualified'] for z in r['arms']['assist']['played']) and
                        not any(z['real_qualified'] for z in r['arms']['stock']['played'])]
                book['open_annealing'] = book['complete'] and len(book['qualified_assist_only'])>=2
                mech._write(OUT,book)
                print(case['release'],'bases',len(bases),
                      [(k,[s['inside_legal'] for s in v['simulation']],[(z['score'],z['answered'],z['inner']) for z in v['played']])
                       for k,v in arms.items()],flush=True)
        finally:
            a.close()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run'))
    {'seal':seal,'run':run}[p.parse_args().stage]()
