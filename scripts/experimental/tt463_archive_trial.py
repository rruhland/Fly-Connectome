"""Verify the stronger far partner on genuine past misses and protected points."""
from contextlib import closing,contextmanager,nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt456_retained_returns as retained, tt457_far_net_recovery as prior
from . import tt462_streak_witness as native, tt463_reactive_repair as next_
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import mujoco
from .tt37_opponent_audit import CourtClearance,guarded,verify_clearance
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt463_reactive_repair');PLAN=ROOT/'protocol.json';RAW=ROOT/'physical.json.gz'
AR=Path('artifacts');C,MP=prior.C,prior.MP
GOOD='protected'
STUDY=(
    ('462','witness',0,'net_medium'),('462','witness',1,'net_short'),('462','10',0,'left_edge'),
    ('456','before',4804,'net_fast'),('456','before',10388,'wide_floor'),
    ('457','ordinary',4377,'endline_opening_feed'),('457','tt411',13098,'net_medium'),
    ('462','witness',2,GOOD),('457','mixed',11913,GOOD),('457','ordinary',4361,GOOD),
    ('457','tt444',3665,'no_playable_feed'),
)


def item(row):
    if row[0]=='462':
        file=native.ROOT/(('witness' if row[1]=='witness' else f'streak-{int(row[1]):02d}')+'.json.gz')
        item=_read(file)['points'][row[2]];return dict(scope='motor',path=str(file),idx=row[2],tag=row[-1],id=item['card']['id'],
             card=item['card'],shot=item['shot'],ready=_read(retained.motor.T.b.SOURCE)['ready'],u=item['actions'],
             actual_events=item['events'],actual_placements=item['placements'])
    if row[0]=='456':
        file=retained.ROOT/'new-games.json.gz';item=next(w for w in _read(file)['rows'] if w['id']==row[2]);d=_read(retained.PLAN)
        c=next(w for w in d['assessment'] if w['id']==row[2]);kind=row[1]
        return dict(scope='motor',path=str(file),idx=None,tag=row[-1],id=c['id'],card=c,shot=d['shots'][str(c['id'])],
                   ready=_read(retained.motor.T.b.SOURCE)['ready'],u=item[kind+'_tape'],actual_events=item[kind+'_events'],
                   placement_sha256=item[kind]['placements'])
    source,c,s,ready=prior.info(row[1],row[2]);return dict(scope=row[1],path=str(prior.SOURCES[row[1]]),idx=None,tag=row[-1],id=c['id'],
              card=c,shot=s,ready=ready,u=source['actions'],actual_events=source['events'],actual_placements=source['placements'])


def seal():
    cases=[item(row) for row in STUDY]
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Physical solver, sealed measured source or held controls changed')
        return p,cases
    x={Path(__file__),Path(next_.__file__),Path(prior.__file__),retained.PLAN,*[Path(r['path']) for r in cases]}
    p=dict(schema=next_.PROFILE,pins={str(f):_hash(f) for f in sorted(x)},
           recruited=[{k:r[k] for k in ('scope','path','idx','tag','id','card','shot')} for r in cases],
           readout='Physically reissue every archived full signed control. The enhanced opponent may act from the same actual '
                   'observed current state only. Grade new far legal payouts only on a verified identical preserved last own '
                   'legal landing and preceding native score/contact prefix. If past the original point tape, allow native '
                   'ball continuation under zero near command only to test first additional far legal landing or actual point end. '
                   'Keep trajectories, untouched default, and TT457-only as distinct roles. Native CAD for new physical arms.',
           criteria='At least one new real far legal answer beyond TT457 at the same genuine earned own ball. Preserve complete '
                    'known paid compact/ordinary/mixed sequences on controls. The independently held 99% question belongs '
                    'to the prospectively separate TT464 panel; this deficit-enriched trial cannot estimate prevalence.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p);return p,cases


@contextmanager
def world(r):
    scope=r['scope'];h=r['ready']
    if scope=='motor':
        with native.court(h) as (a,c):yield a,c
        return
    provider=prior.law.OP if scope in ('ordinary','mixed') else C.core
    with prior.world(scope,h) as a, closing(provider.arena(detail='cad')) as cad:
        yield a,CourtClearance(cad.model,articulated=True)


def run_one(a,cad,r,role):
    card=r['card'];checks=[];T=r['actual_events'];current=100+len(r['u']);before=sum(z['kind']=='legal_return' and z['side']==-1 for z in T)
    a.launch(r['shot'],card=card);a.partner.reset(seed=card['seed']);guarded(a,cad)
    ctx=nullcontext() if role=='stock' else next_.enabled(checks,net_only=role=='net_only');start=process_time();z=None
    actual_later=False;t=None
    with ctx:
        for k in range(current):
            if k>=len(r['u']) and not any(c['accepted'] for c in checks):break
            u=r['u'][k] if k<len(r['u']) else np.zeros(len(a.joints))
            z=a.exchange(u,MP.FAR_COMMAND);events=z[-1]['events'];t=k+1
            if any(e['kind']=='legal_return' and e['side']==-1 for e in events) and sum(
                 e['kind']=='legal_return' and e['side']==-1 for e in a.events)>before:actual_later=True;break
            if z[2] or z[3]:break
    verify_clearance(a)
    cad_data=mujoco.MjData(cad.model);cad_data.qpos[:]=a.data.qpos;
    last_clear=min(cad.distances(cad_data,horizon=.025),default=None,key=lambda v:v[2]);result=a.clearance_result()
    out=a.point_placements();e=a.events.copy();terminal=next((v for v in e if v['kind'] in ('point','timeout','let')),None)
    if role=='stock':
        P=digest_json(r['actual_placements']) if 'actual_placements'in r else r['placement_sha256']
        if digest_json(e)!=digest_json(T) or digest_json(out)!=P:raise ValueError(f'Exact prior source did not repeat {r["id"]}')
    if any(g['target']!=h['target'] or g.get('portfolio')!=h.get('portfolio') for g,h in zip(out['requested'],r.get('actual_placements',out)['requested'])):
        raise ValueError('Existing independent requested physical targets changed')
    legal=[v for v in T if v['kind']=='legal_return' and v['side']==1];t0=legal[-1]['time'] if legal else None
    same=bool(t0 is not None and digest_json([v for v in e if v['time']<=t0])==digest_json([v for v in T if v['time']<=t0]))
    return dict(role=role,near=MP.audit(e,opening_side=1)['learner'],far=len(out['delivered']),preserved_legal_feed=same,
                matched_far_add=bool(same and actual_later),actual_far_beyond_old=actual_later,end=terminal,
                events=e,placements=out,checks=checks,commands=t,elapsed_s=float(a.data.time),
                clearance=dict(**result,terminal=last_clear),process_cpu_s=process_time()-start)


def run():
    p,cases=seal();x=_read(RAW) if RAW.exists() else dict(plan=_hash(PLAN),rows=[])
    if x['plan']!=_hash(PLAN):raise ValueError('Changed sealed native pilot')
    for r in cases[len(x['rows']):]:
        with world(r) as (a,cad):rr=[run_one(a,cad,r,s) for s in ('stock','net_only','extended')]
        x['rows'].append(dict(id=r['id'],tag=r['tag'],source=r['path'],runs=rr));_write(RAW,x)
        print('TT463 physically matched',r['id'],r['tag'],[(a['role'],a['near'],a['far'],a['matched_far_add'],a['clearance']['penetration_samples'],
              [(j['stage'],j['accepted']) for j in a['checks'] if j['mode']=='extra_physical']) for a in rr],flush=True)
    protected=[z for z in x['rows'] if z['tag'] in (GOOD,'no_playable_feed')]; preserve={}
    for z in protected:
        a=z['runs'][0];b=z['runs'][-1];preserve[str(z['id'])]=digest_json([a['events'],a['placements']])==digest_json([b['events'],b['placements']]);
    wins=[z['id'] for z in x['rows'] if z['runs'][2]['matched_far_add'] and not z['runs'][1]['matched_far_add']]
    y=dict(physical=_hash(RAW),new_matched_far_replies=wins,protected=preserve,all_clear=not any(a['clearance']['penetration_samples']
           or (a['clearance']['terminal'] is not None and a['clearance']['terminal'][2]<0.) for r in x['rows'] for a in r['runs']),
           diagnostics_cpu_s=sum(a['process_cpu_s'] for r in x['rows'] for a in r['runs']));_write(ROOT/'results.json',y);print(y,flush=True)


if __name__=='__main__':run()
