"""New independent test of the fixed TT529 pulse as a coupled whole-arm movement."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic,process_time
from unittest.mock import patch
import os

import numpy as np
import mujoco

from . import tt529_pulse_course as original
from . import tt521_full_streaks as historical
from . import tt524_snapshot_cache as helper_state
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T=original.T
ROOT=Path('artifacts/tt533_coupled_movement')
PLAN=ROOT/'protocol.json'
SOURCES=ROOT/'source-corpus.json.gz'
SEED=5331211


def freeze_helpers():
    a=T.M.WORLD[0][0]
    maps,logs=helper_state.chain()
    return dict(data=[helper_state.workspace(o) for o in helper_state.isolated(a)],
                runtime=helper_state.collect_runtime(a,maps,logs),maps=maps,logs=logs)


def restore_helpers(saved):
    a=T.M.WORLD[0][0]
    for o,data in zip(helper_state.isolated(a),saved['data'],strict=True):
        mujoco.mj_copyData(o.data,o.model,data)
    for mapping in saved['maps']:mapping.clear()
    for log in saved['logs']:log.clear()
    helper_state.install_runtime(a,saved['maps'],saved['logs'],saved['runtime'])


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(parents=True,exist_ok=True)
    prior=original.check();old=original.report(prior)
    if not old['complete'] or old['admitted']:raise ValueError('Keep TT529 failed gate and TT533 distinct')
    excluded={c['id'] for c in prior['cases']}
    W=[w for w in _read(original.SOURCES)['rows'] if w['id'] not in excluded]
    for row in _read(T.C.CORPUS)['rows']:
        if row['key'].startswith('stock/') and row['id'] not in excluded:
            W.append(dict(row,key='tt516/'+row['key']))
    _write(ROOT/'enrollment-preflight.json',dict(new_native_controls=0,
        note='TT521/527 ordinary archives alone had only one unused wide-long parent after TT529 exclusions. '
             'Add existing unaltered TT516 natural stock archives before protocol seal; keep the same16 strata, '
             'source-parent exclusion, hash rule and public reachability. No pulse outcome was opened on new panel.'))
    rails=_read(Path('artifacts/tt499_predictive_state/static-geometry.json'))
    limits=[np.asarray(rails[k]) for k in ('stride','low','high')]
    files=[]
    for i in range(16):
        f=historical.ROOT/f'streak-{i:02d}-stock.json.gz';files.append(f)
        for j,p in enumerate(_read(f)['points']):
            if p['card']['id'] in excluded:continue
            g=dict(p['record'],terminal=p['terminal'])
            w=T.C.pack(g,T.C.stock_rows(g['public_demonstration'],limits),p['card'],
                       f'tt521/{i}/{j}',p['shot'])
            w.update(source_file=str(f),source_sha256=_hash(f),point_index=j)
            W.append(T.C.servo.util.normalize(w))
    available=[dict(key=w['key'],id=w['id'],leg=r['leg'],scope=w['card']['exposure'],kind=r['kind'],
                    terminal=r['terminal'],cut_x=r['cut']['x'][0],touch=r['touch'])
               for w in W for r in w['receipt'] if r['cut'] is not None and r['kind'] in T.C.KINDS]
    choices=[];used=set(excluded)
    def take(candidates,n,role):
        for c in sorted(candidates,key=lambda c:digest_json([SEED,c['id'],c['leg']])):
            if c['id'] in used:continue
            used.add(c['id']);choices.append(dict(c,role=role));n-=1
            if n==0:return
        raise ValueError(f'Cannot fill predeclared {role}: {n} missing')
    for kind in ('short','long','other'):
        take([c for c in available if c['scope']=='lateral' and c['kind']==kind],2,'wide_fault')
    take([c for c in available if c['scope']=='compact' and c['kind']!='legal'],2,'compact_fault')
    for width in ('compact','lateral'):
        for sign in (-1,1):
            take([c for c in available if c['scope']==width and c['kind']=='legal' and c['leg']<=3
                  and sign*c['cut_x']>=0],2,'paid_control')
    for i,c in enumerate(choices):c['index']=i
    keys={c['key'] for c in choices}
    _write(SOURCES,dict(rows=[w for w in W if w['key'] in keys]))
    p=dict(schema='tt533_whole_arm_pulse_independent_natural_panel_v1',seed=SEED,cases=choices,
        excluded_tt529_releases=sorted(excluded),dose_m=.024,core=1,niceness=6,
        pins={str(f):_hash(f) for f in (Path(__file__),Path(original.pulse.__file__),original.PLAN,
             original.ROOT/'results.json',SOURCES,T.C.CORPUS,historical.PLAN,*files)},
        amendment='TT529 pure-velocity/protected15mm-center gate remains FAILED. Parent authorizes a NEW '
                  'whole-arm movement study because +.024 earned four distinct answered repairs but also one '
                  'paid loss. No change to action, phase, dose, weights, original result or eight development cases. '
                  'TT533 has no pure-velocity/fixed-center interpretation or geometry proxy promotion gate.',
        enrollment='Only actual unchanged stock outcome and current public reachability select targets. '
                   'Six wide misses(two each short,long,other),two compact misses,eight paid controls(four each '
                   'width,observed x signs balanced). All16 distinct releases exclude every TT529 development parent. '
                   'Source TT516/521/527 ordinary draws are historical, source-disjoint from pulse practice, not new draws.',
        actor='Exact fixed TT529 observed-gap normal pulse and nominal-reference architecture. Scope/width/kind/ID '
              'are evaluator enrollment fields, never policy inputs. Current public x,q,ref and own phase memory only.',
        score='All16 cases both stock and fixed +.024 are physically played from identical prefix and incoming. '
              'Actual own legal and physical answer primary; following own payoff separate because next ball can differ. '
              'Missing targets/caps not misses. Original240control suffix bound. Record all regressions.',
        gate='Complete resolved same-incoming target outcomes; >=3 distinct new answered repairs including>=2wide; '
             '<=1 paid-control target loss out of8; positive net target legality; combined actual target+following '
             'legal count exceeds stock. Independent signed replay/clearance of new gains and paid losses before '
             'unseen whole-game enrollment. No amplitude or eligibility search on this panel.',
        deployment_if_pass='Freeze +.024 with the existing repeated public receive trigger on ALL eligible approaches; '
             'no width assignment or new sign gate. Public observed normal gap already conditions movement continuously. '
             'Then source-disjoint fresh full streaks versus unchanged stock, preallocated before scoring; exclude '
             'TT528residue11,TT532residue9,TT530fresh and every actual/reserved manifest. No training during exam.')
    _write(PLAN,p);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT533 input changed: {f}')
    return p


def report(p):
    rows=[_read(ROOT/f"case-{c['index']:02d}.json.gz")['summary'] for c in p['cases']
          if (ROOT/f"case-{c['index']:02d}.json.gz").exists()]
    repairs=[r for r in rows if r['comparison']['stock']==0 and r['comparison']['alt']==1 and r['comparison']['alt_power']]
    losses=[r for r in rows if r['role']=='paid_control' and r['comparison']['alt']==0]
    legal=[sum(r['comparison'][k]==1 for r in rows) for k in ('stock','alt')]
    next_legal=[sum(r['comparison'][k] for r in rows) for k in ('stock_next','alt_next')]
    complete=len(rows)==16
    resolved=all(r['comparison']['same_incoming'] and r['comparison']['stock'] is not None
                 and r['comparison']['alt'] is not None for r in rows)
    go=(complete and resolved and len(repairs)>=3 and sum(r['scope']=='lateral' for r in repairs)>=2
        and len(losses)<=1 and legal[1]>legal[0] and sum([legal[1],next_legal[1]])>sum([legal[0],next_legal[0]]))
    out=dict(protocol_sha256=_hash(PLAN),complete=complete,resolved=resolved,gate_passed=go,
        target_legal_stock_pulse=legal,following_legal_stock_pulse=next_legal,
        answered_repairs=[dict(id=r['id'],leg=r['leg'],kind=r['kind'],width=r['scope']) for r in repairs],
        paid_losses=[dict(id=r['id'],leg=r['leg'],width=r['scope']) for r in losses],rows=rows)
    _write(ROOT/'results.json',out);return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,6-os.getpriority(os.PRIO_PROCESS,0)))
    wall,cpu=monotonic(),process_time();T.C.worker((p['core'],))
    W={w['key']:w for w in _read(SOURCES)['rows']}
    for c in p['cases']:
        dest=ROOT/f"case-{c['index']:02d}.json.gz"
        if dest.exists():continue
        w=W[c['key']]
        with patch.object(T.M.C.core,'draw',T.family_law(w)),T.C.NEAR.local.partner.enabled([]):
            s=T.prepare(w,c);branches=[];helpers=freeze_helpers()
            for amount in (0.,.024):
                restore_helpers(helpers)
                with patch.object(T.tilt,'clone',original.pulse.clone):b=T.branch(w,c,s,amount)
                branches.append(b)
                print('TT533 coupled',c['id'],c['leg'],c['scope'],c['role'],c['kind'],amount,b['target'],b['next_own'],flush=True)
        summary=dict(**c,comparison=T.compare(*branches),prefix_cpu_s=s['prefix_cpu_s'],
                     suffix_cpu_s=sum(b['cpu_s'] for b in branches))
        _write(dest,dict(case=c,summary=summary,branches=branches))
        r=report(p)
        print('TT533 cumulative',r['target_legal_stock_pulse'],r['following_legal_stock_pulse'],
              r['answered_repairs'],r['paid_losses'],flush=True)
    r=report(p)
    _write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=monotonic()-wall))
    print('TT533 gate',r['gate_passed'],flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'))
    args=a.parse_args()
    if args.stage=='seal':
        p=seal();print(_hash(PLAN),p['cases'],flush=True)
    elif args.stage=='native':native()
    else:print(report(check()))
