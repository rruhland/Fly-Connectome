"""Identify a motor-side optical chart from already issued, scored handoffs."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from time import process_time

import numpy as np

from . import tt559_learner_body as practice, tt553_preference_fit as frozen
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt570_motor_chart')
PLAN, OUT = (ROOT/n for n in ('protocol.json', 'archive-results.json'))
TRAVEL = np.array([.050, .055, .050])
H = .22
RIDGE = .28
MATERIAL = .025
TOL = 2.e-9


def fork(actor):
    g = copy(actor)
    g.observed = copy(actor.observed)
    g.observed.sensor = copy(actor.observed.sensor)
    g.prior = copy(actor.prior)
    g.prior.samples = actor.prior.samples.copy()
    g.onsets = []
    return g


def clipped_latent(z):
    return z/max(1., np.linalg.norm(z))


def bounded_input(x, z):
    if x is None or x[4] >= -.9 or not -.49 > x[1] > -1.62 or x[2] <= .77:
        return x
    z = np.asarray(z)
    if not np.any(z):
        return x
    q = x.copy(); q[:3] += TRAVEL*clipped_latent(z)
    # Keep the stock decision/temporal branch intact. No synthetic visibility,
    # outbound cue or early/late eligibility crossing is supplied to the motor.
    floor = -.57 if x[1] > -.57 else -1.62
    ceiling = -.49 if x[1] > -.57 else -.57
    q[1] = np.clip(q[1], floor+1.e-8, ceiling-1.e-8)
    q[2] = max(.77000001, q[2])
    return q


def command(actor, x, q, ref, calibration, z, *, advance):
    if not advance:
        actor = fork(actor)
    y = bounded_input(x, z)
    if y is x:
        return actor.command(x, q, ref, *calibration)
    # If actuated, store only the nominal optical state for the following
    # clock. The state produced by the alternative motor readout is discarded.
    other = actor if not advance else fork(actor)
    u = other.command(y, q, ref, *calibration)
    if advance:
        actor.command(x, q, ref, *calibration)
    return u


def context(x, q, ref):
    return np.r_[1., np.clip([x[0]/.28,(x[1]+1.0)/.45,(x[2]-1.)/.19,
                    (x[4]+3.5)/1.5,x[5]/2.,q[0]/.8,(ref[1]-q[1])/.18],-2.,2.)]


def recipe():
    if PLAN.exists():
        d = _read(PLAN)
        if any(_hash(Path(f)) != v for f, v in d['pins'].items()):
            raise ValueError('Changed frozen TT570 archive, policy or enrollment')
        return d
    base = _read(practice.PLAN)
    body = _read(practice.RESULT)
    cases = []
    denied = {c['id'] for c in _read(frozen.R.PLAN)['assignments']}
    for c, row in zip(base['cases'], body['rows'], strict=True):
        if c.get('known_exact_regression_diagnostic'):
            continue
        assert c['id'] not in denied and c['id'] == row['id']
        is_answered_repair = not c['paid'] and row['roles'].get('half',{}).get('paid',{}).get('powered',False)
        choice = 'half' if is_answered_repair else 'fallback'
        evidence = str(practice.path(c,choice))
        cases.append(dict(id=c['id'], leg=c['leg'], width=c['width'], evidence=evidence,
            role='repaired' if is_answered_repair else 'protected' if c['paid'] else 'failed_unhelped',
            also_improved_next=bool(c['paid'] and row['preferred']), original_source=c['source'],
            point_index=c['point_index']))
    assert len(cases) == len({c['id'] for c in cases}) == 24
    stock = frozen.R.rails.stock
    paths = (Path(__file__),practice.PLAN,practice.HALF,practice.RESULT,frozen.TRAIN,frozen.R.PLAN,
             Path(frozen.__file__),Path(stock.__file__),stock.WEIGHTS,Path(stock.base.__file__),
             stock.base.ROOT/'residual.npz',stock.base.source.MP.BANK,stock.base.source.PLAN,
             frozen.R.rails.CALIBRATION,stock.early.ROOT/'prior.npz',
             *[Path(c[k]) for c in cases for k in ('evidence','original_source')])
    d = dict(schema='tt570-frozen-motor-chart-archive-authority', cases=cases,
         pins={str(f):_hash(f) for f in paths}, offset_semiaxes_m=TRAVEL.tolist(),
         section=H, ridge=RIDGE, material=MATERIAL, parity=TOL,
         probe='Same current optical x,q, actual issued servo reference, ordinary history. Alter only the three '
               'position coordinates in an ephemeral current motor readout. No change to observation, observed '
               'velocity, or stored motor history. Keep the ordinary range/phase activation boundaries. Observe '
               'measured issued-minus-ordinary action on the same coached body state, not an across-trajectory '
               'joint subtraction. Warm the frozen actor from the contiguous archive inception at its genuine '
               'phase zero. Retain only clocks where the ordinary signed readout matches the actually logged '
               'ordinary signed option at this body to numerical tolerance. Gapped history ends reconstruction.',
         outcomes='All earlier 24 TT559 non-diagnosed unique receipts. Use only true repaired and answered half-help '
                  'motions for positive target labels, all prior paid contexts as zero anchors, including paid '
                  'contexts that physically improved the next receipt. Do not fill the unhelped missed root with '
                  'a zero target. The older TT553 lesson bank is already part of the frozen motor and is neither '
                  'a held payout source nor additional teaching for this primary gate.',
         evaluation='First calculate bounded one-clock oracle projections for local span, never deploy them. Then '
                    'leave each entire release out, fitting the same small ridge contextual readout for chart and '
                    'rank-three additive issued motor output with physical clipping. Use real nonlinear frozen '
                    'motor rereadouts for chart scoring and equal release weight. Compare to exact zero.',
         gate='At least 60% of material scored lesson clocks reconstruct nominal signed parity, at least eight repaired '
              'roots and eight paid anchors. Median feasible diagnostic oracle reduces at least 25% of squared '
              'signed residual energy. Actual chart readout reduces lesion residual RMS by at least 8% against '
              'zero and 3% relative to rank-three control, with four distinct repaired roots beating zero by '
              'at least 5% RMS. At most one earlier paid anchor has RMS change above .075. A negative chart gate '
              'does not authorize new physical allocation or an older-donor tuning pass.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,d);return d


def initial_previous(row):
    q = np.asarray(row['q']); prev = q.copy(); prev[:5] -= .05*np.asarray(row['feature'][16:21]); return prev


def deck(p):
    calibrate = tuple(np.asarray(x) for x in _read(frozen.R.rails.CALIBRATION)['rows'][0]['record']['calibration'])
    A = []
    for c in p['cases']:
        d = _read(Path(c['evidence'])); cut = d['cut']; tape = d['public_issued']
        if c['role'] == 'repaired':
            assert d['matched'] and d['graded']['legal'] and not d['original']['legal'] and d['graded']['powered']
        if c['role'] == 'protected':
            assert d['original']['legal']
        source = _read(Path(c['original_source']))['points'][c['point_index']]
        if cut is None or not tape:
            A.append(dict(case=c, public=0, seen=0, exact=0, material=0, exact_material=0, rows=[]));continue
        assert source['actions'][:cut['t']] == d['actions'][:cut['t']]
        a = frozen.Player('learned');a.t = cut['t']; a.prior.tick = a.prior.next = cut['t']
        a.q_last = initial_previous(tape[0]); a.observed.sensor.q = a.q_last[:5].copy()
        a.observed.latched = True
        rows=[]; exact=0; material=0; exact_material=0; seen=0; discrepancies=[]
        expected = cut['t']
        for w in tape:
            x,q,r,u = (np.asarray(w[k]) for k in ('x','q','ref','base'))
            if bounded_input(x, np.ones(3)*.01) is x:
                continue
            # Use factual zero anchors only if the original unperturbed signed
            # trace is the issued trace through this clock.
            if c['role']=='protected' and source['actions'][w['t']] != d['actions'][w['t']]:
                continue
            y = np.asarray(w['issued'])[:5]-u[:5] if c['role']=='repaired' else np.zeros(5)
            is_material = np.max(abs(y)) > MATERIAL
            material += int(is_material)
        for w in tape:
            if w['t'] != expected:
                break
            expected+=1
            x,q,r,u = (np.asarray(w[k]) for k in ('x','q','ref','base'))
            stable = c['role']!='protected' or source['actions'][w['t']]==d['actions'][w['t']]
            if not stable:
                break
            y = np.asarray(w['issued'])[:5]-u[:5] if c['role']=='repaired' else np.zeros(5)
            hot = bounded_input(x, np.ones(3)*.01) is not x
            state = fork(a) if hot else None
            current = a.command(x,q,r,*calibrate)
            if not hot or c['role']=='failed_unhelped':continue
            seen+=1
            err = float(np.max(abs(current-u))); discrepancies.append(err)
            if err>TOL:continue
            exact+=1;exact_material+=int(np.max(abs(y))>MATERIAL)
            B = np.eye(3)*H
            C = np.stack([(command(state,x,q,r,calibrate,b,advance=False)[:5]-
                           command(state,x,q,r,calibrate,-b,advance=False)[:5])/(2.*H) for b in B],axis=1)
            # Never use this per-row target-dependent fit in a policy. It is a
            # generous mathematical span bound even for a nonlinear controller.
            z = clipped_latent(np.linalg.solve(C.T@C+.015*np.eye(3),C.T@y))
            oj=C@z; on=command(state,x,q,r,calibrate,z,advance=False)[:5]-current[:5]
            rows.append(dict(t=w['t'],x=x,q=q,ref=r,y=y,u=u,phi=context(x,q,r),jac=C, oracle=oj,
                nonlinear_oracle=on,state=state))
        A.append(dict(case=c, public=len(tape), seen=seen, exact=exact, material=material,exact_material=exact_material,
                      max_nominal_difference=max(discrepancies,default=0.), rows=rows))
    return A,calibrate


def design(r,j):
    return np.einsum('ij,k->ijk', j,r['phi']).reshape(5,-1)


def fit(sample,chart,pca=None):
    d = len(sample[0]['rows'][0]['phi']);G=RIDGE*np.eye(3*d);p=np.zeros(3*d)
    for a in sample:
        for r in a['rows']:
            A=design(r,r['jac'] if chart else pca)
            k=1./len(a['rows'])
            G+=k*(A.T@A);p+=k*(A.T@r['y'])
    return np.linalg.solve(G,p).reshape(3,d)


def report(rows):
    def balanced(g, keys):
        return {k:float(np.sqrt(np.mean([r[k] for r in g]))) for k in keys} if g else {}
    eligible=[r for r in rows if r['measured_rms2'] is not None]
    lesions=[r for r in eligible if r['case']['role']=='repaired']
    paid=[r for r in eligible if r['case']['role']=='protected']
    positive = balanced(lesions, ('measured_rms2','chart_rms2','direct_rms2','oracle_rms2','nonlinear_oracle_rms2'))
    prior = balanced(paid, ('chart_rms2','direct_rms2'))
    material=sum(r['material'] for r in rows if r['case']['role']=='repaired')
    parity=sum(r['exact_material'] for r in rows if r['case']['role']=='repaired') / max(1,material)
    authority=[1.-r['oracle_rms2']/r['measured_rms2'] for r in lesions if r['measured_rms2']>0]
    gates=dict(valid_archived_motor_history=parity>=.60 and len(lesions)>=8 and len(paid)>=8,
               meaningful_chart_span=bool(authority and np.median(authority)>=.25),
               beats_zero=positive.get('chart_rms2',1.) <= .92*positive.get('measured_rms2',0.),
               beats_direct=positive.get('chart_rms2',1.) <= .97*positive.get('direct_rms2',0.),
               four_repaired_held_gains=sum(0. < r['chart_rms2'] <= .95**2*r['measured_rms2'] for r in lesions)>=4,
               guards_paid_zero=sum(r['chart_rms2']>.075**2 for r in paid)<=1)
    return dict(advance=all(gates.values()), gates=gates, release_balanced_repaired_rms=positive,
          release_balanced_paid_action_rms=prior, chart_paid_over075=sum(r['chart_rms2']>.075**2 for r in paid),
          direct_paid_over075=sum(r['direct_rms2']>.075**2 for r in paid), parity_material=parity,
          chart_oracle_median_fraction_of_squared_error_removed=float(np.median(authority)) if authority else None,
          reconstructed_repaired=len(lesions), reconstructed_paid=len(paid))


def run():
    start=process_time(); p=recipe();A,calibrate=deck(p)
    graded=[]
    sample=[a for a in A if len(a['rows'])>=4]
    for a in A:
        t={k:v for k,v in a.items() if k!='rows'}
        if len(a['rows'])<4:
            graded.append(dict(**t,measured_rms2=None));continue
        others=[b for b in sample if b['case']['id']!=a['case']['id']]
        M=sum(sum(np.outer(z['y'],z['y']) for z in b['rows'])/len(b['rows']) for b in others)
        _,V=np.linalg.eigh(M)
        # Same three coefficients, context, amount envelope, current actuator
        # bounds and leave-release-out split as the chart. Only basis differs.
        direct_basis=.24*V[:,-3:]
        W, U=fit(others,True),fit(others,False,direct_basis)
        proof=[]
        for r in a['rows']:
            u=r['u']; x,q,ref = (r[k] for k in ('x','q','ref')); step,lo,hi=calibrate
            z=clipped_latent(W@r['phi'])
            u_chart=command(r['state'],x,q,ref,calibrate,z,advance=False)
            raw=direct_basis@clipped_latent(U@r['phi'])
            u_direct=frozen.R.rails.limit_signed(u[:5]+raw,ref[:5],step[:5],lo[:5],hi[:5])
            proof.append(dict(t=r['t'], target_delta=r['y'].tolist(), center_x=x.tolist(), chart_offset=(TRAVEL*z).tolist(),
                chart_issued_delta=(u_chart-u)[:5].tolist(), direct_issued_delta=(u_direct-u[:5]).tolist(),
                bounded_linear_oracle_delta=r['oracle'].tolist(), bounded_nonlinear_oracle_delta=r['nonlinear_oracle'].tolist()))
        Y=np.array([r['target_delta'] for r in proof]);mse=lambda k:float(np.mean((np.array([r[k] for r in proof])-Y)**2))
        graded.append(dict(**t,measured_rms2=float(np.mean(Y**2)), chart_rms2=mse('chart_issued_delta'),
            direct_rms2=mse('direct_issued_delta'),oracle_rms2=mse('bounded_linear_oracle_delta'),
            nonlinear_oracle_rms2=mse('bounded_nonlinear_oracle_delta'), rows=proof, trained_without_release=a['case']['id']))
    result=report(graded);_write(OUT,dict(protocol_sha256=_hash(PLAN), cpu_s=process_time()-start, **result, rows=graded))
    print('TT570',result,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','archive'));v=a.parse_args()
    recipe() if v.stage=='seal' else run()
