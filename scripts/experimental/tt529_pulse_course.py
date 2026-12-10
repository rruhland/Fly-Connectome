"""Bounded physical authority screen of a distinct camera-paced normal-rate primitive."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt516_tilt_trials as T
from . import tt527_shadow_replication as archive
from . import tt529_velocity_pulse as pulse
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt529_velocity_pulse')
PLAN = ROOT/'protocol.json'
SOURCES = ROOT/'source-corpus.json.gz'
SEED = 5291211
DOSES = (0., -.024, .024)


def recovery():
    """Native event times delimit the retrospective audit, never the motor cue."""
    rows = []
    for f in sorted(archive.ROOT.glob('streak-*-*.json.gz')):
        d = _read(f)
        role = f.name.split('-')[-1].split('.')[0]
        for p in d['points']:
            obs = p['record']['public_demonstration']
            ready = np.asarray(obs[0]['q'])
            for j,o in enumerate(p['placements']['delivered'][1:], 1):
                k = min(int(o['far_contact']['time']*60.), len(obs)-1)
                q = np.asarray(obs[k]['q']);ref = np.asarray(obs[k]['ref'])
                velocity = (q-np.asarray(obs[max(0,k-1)]['q']))*60.
                rows.append(dict(source=str(f),source_sha256=_hash(f),release=p['card']['id'],leg=j,
                    role=role,width=p['card']['exposure'],next_paid=o['near_landed'],
                    q_error_rad=float(max(abs(q-ready))),reference_error_rad=float(max(abs(ref-ready))),
                    joint_speed_rad_s=float(max(abs(velocity)))))
    out = dict(rows=rows,new_native_controls=0,n=len(rows),
        max_q_error_rad=max(r['q_error_rad'] for r in rows),
        max_reference_error_rad=max(r['reference_error_rad'] for r in rows),
        interpretation='All nominal references are ready and actual body essentially settled before later far hits. '
        'Passive recovery timing/carry momentum does not explain TT527. Earlier preparation is a distinct intervention.')
    _write(ROOT/'recovery-audit.json',out)
    return out


def seal():
    if PLAN.exists():
        return check()
    ROOT.mkdir(parents=True,exist_ok=True)
    recovery()
    rails = _read(Path('artifacts/tt499_predictive_state/static-geometry.json'))
    limits = [np.asarray(rails[k]) for k in ('stride','low','high')]
    W=[]
    files=[]
    for i in range(24):
        f=archive.ROOT/f'streak-{i:02d}-stock.json.gz';files.append(f)
        for j,p in enumerate(_read(f)['points']):
            g=dict(p['record'],terminal=p['terminal'])
            w=T.C.pack(g,T.C.stock_rows(g['public_demonstration'],limits),p['card'],
                       f"tt527/{i}/{j}",p['shot'])
            w.update(source_file=str(f),source_sha256=_hash(f),point_index=j)
            W.append(T.C.servo.util.normalize(w))
    choices=[];used=set()
    def order(c):return digest_json([SEED,c['id'],c['leg']])
    available=[dict(key=w['key'],id=w['id'],leg=r['leg'],scope=w['card']['exposure'],kind=r['kind'],
                    terminal=r['terminal'],cut_x=r['cut']['x'][0],touch=r['touch'])
               for w in W for r in w['receipt'] if r['cut'] is not None]
    def take(candidates,n,role):
        for c in sorted(candidates,key=order):
            if c['id'] in used:continue
            used.add(c['id']);choices.append(dict(c,role=role));n-=1
            if n==0:return
        raise ValueError(f'Insufficient distinct actual {role} sources')
    for kind in ('short','long'):
        take([c for c in available if c['scope']=='lateral' and c['kind']==kind and c['touch'] and c['leg']<=6],2,'fault')
    for width in ('compact','lateral'):
        for sign in (-1,1):
            take([c for c in available if c['scope']==width and c['kind']=='legal' and c['leg']<=2
                  and sign*c['cut_x']>=0],1,'paid_control')
    choices.sort(key=lambda c:(c['role']!='paid_control',order(c)))
    for i,c in enumerate(choices):c['index']=i
    _write(SOURCES,dict(rows=W))
    pins=[Path(__file__),Path(pulse.__file__),Path(T.__file__),Path(T.tilt.__file__),
          Path(pulse.reference.__file__),T.tilt.stock.WEIGHTS,T.C.NEAR.ROOT/'residual.npz',SOURCES,
          Path('artifacts/tt499_predictive_state/static-geometry.json'),*files]
    p=dict(schema='tt529_public_biphasic_normal_velocity_feasibility_v1',seed=SEED,cases=choices,
        pins={str(f):_hash(f) for f in pins},amplitudes_m=DOSES,core=1,niceness=6,
        phase='Current public normal gap (observed ball minus RGB-calibrated blade center) .80→.02m, '
              'monotone clipped progress; normal target offset amplitude*sin(pi*progress). '
              'Zero offset at both ends, no native contact timing, queued path or time/ID input.',
        action='Unchanged instantaneous TT503 target; generic calibrated local pose Jacobian maps normal '
               'translation while preserving face. Own nominal untilted reference accumulator advances; '
               'actual signed output uses real reference and original slew/joint rails. Hand back on first '
               'observed outward vy>.7. Public x/q/ref alone. No near simulator, forecast score or backprop.',
        evidence='All8 distinct TT527 stock receipts are development. Four touched natural wide faults '
                 '(two short/two long), four actual paid controls across widths and current observed x signs. '
                 'All three physical alternatives retain negative outcomes. Repeat0 exact archived commands/events.',
        gate='Before more acquisition require >=2 distinct new legal+answered fault receipts at a fixed '
             'nonzero amplitude, <=1 paid target loss, every paid-control contact transverse change<=.015m '
             'where actual contact exists, and >=.20m/s same-time induced blade-center normal velocity '
             'on at least one paid control. These native audit quantities only gate feasibility, never learn policy.',
        continuation='Record next actual own payoff separately; changed next incoming is not a second matched rescue. '
                     'Original240control suffix cap; unresolved target censored, not miss. No nominal-success credit.',
        if_pass='Acquire broader action-balanced actual returns and learn continuous amplitude from public body/ball '
                'and scalar/optical outcomes before source-disjoint full-game assessment. No fixed sign-gate sweep.',
        exclude_new='Any later enrollment excludes TT528 residue11 and artifacts/tt530_role_crossover/fresh/protocol.json '
                    'plus all existing actual/reserved manifests. No new release opened in this feasibility stage.')
    _write(PLAN,p)
    return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT529 pin changed: {f}')
    return p


def native_rate(stock,alt):
    contact=alt['target_contact']
    if contact is None:return None
    t=contact['time'];axes=T.tilt.axes(np.asarray(stock['public'][0]['x']))
    def rate(branch):
        rows=[r for r in branch['native_geometry_audit_only'] if t-.009<=r['time']<=t+.001]
        if len(rows)<3:return None
        dt=np.asarray([r['time'] for r in rows]);dt-=dt.mean()
        return dt@np.asarray([r['center'] for r in rows])/(dt@dt)
    a,b=rate(stock),rate(alt)
    geometry=T.origin.geometry_at(stock,t)
    if a is None or b is None or geometry is None:return None
    normal=geometry[1]
    if normal@axes[2]<0:normal=-normal
    return dict(normal_delta_m_s=float(normal@(b-a)),forward_delta_m_s=float(axes[2]@(b-a)),
                velocity_delta=(b-a).tolist(),same_actual_time=t)


def report(p):
    rows=[]
    for c in p['cases']:
        f=ROOT/f"case-{c['index']:02d}.json.gz"
        if f.exists():rows.append(_read(f)['summary'])
    admitted=[]
    for amount in DOSES[1:]:
        comps=[(r,next(c for c in r['comparisons'] if c['amount']==amount)) for r in rows]
        repairs=[r['id'] for r,c in comps if r['role']=='fault' and c['alt']==1 and c['alt_power']]
        lost=[r['id'] for r,c in comps if r['role']=='paid_control' and c['alt']==0]
        controls=[c for r,c in comps if r['role']=='paid_control']
        preserve=bool(controls) and all(c.get('achieved_contact_transverse_m',float('inf'))<=.015 for c in controls)
        authority=any(abs(c['native_rate']['normal_delta_m_s'])>=.20 for c in controls if c['native_rate'] is not None)
        if len(rows)==8 and len(set(repairs))>=2 and len(lost)<=1 and preserve and authority:admitted.append(amount)
    out=dict(protocol_sha256=_hash(PLAN),rows=rows,complete=len(rows)==8,admitted=admitted)
    _write(ROOT/'results.json',out)
    return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,6-os.getpriority(os.PRIO_PROCESS,0)))
    wall,cpu=monotonic(),process_time();T.C.worker((p['core'],))
    W={w['key']:w for w in _read(SOURCES)['rows']}
    for c in p['cases']:
        dest=ROOT/f"case-{c['index']:02d}.json.gz"
        if dest.exists():continue
        w=W[c['key']]
        with patch.object(T.M.C.core,'draw',T.family_law(w)),T.C.NEAR.local.partner.enabled([]):
            s=T.prepare(w,c);branches=[]
            for amount in DOSES:
                with patch.object(T.tilt,'clone',pulse.clone):b=T.branch(w,c,s,amount)
                branches.append(b)
                _write(ROOT/f"branch-{c['index']:02d}-{amount:+.3f}.json.gz",dict(case=c,branch=b))
                print('TT529 pulse',c['id'],c['leg'],c['role'],c['kind'],amount,b['target'],'next',b['next_own'],flush=True)
        stock=branches[0];comparisons=[]
        for b in branches[1:]:
            z=T.compare(stock,b);z['native_rate']=native_rate(stock,b);comparisons.append(z)
        summary=dict(**c,comparisons=comparisons,prefix_cpu_s=s['prefix_cpu_s'],
                     suffix_cpu_s=sum(b['cpu_s'] for b in branches))
        _write(dest,dict(case=c,summary=summary,branches=branches))
        report(p)
    out=report(p)
    _write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=monotonic()-wall))
    print('TT529 completed admitted',out['admitted'],flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'))
    args=a.parse_args()
    if args.stage=='seal':
        p=seal();print(_hash(PLAN),p['cases'],flush=True)
    elif args.stage=='native':native()
    else:print(report(check()))
