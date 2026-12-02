"""Fresh paired full points before and after forty earned TT275 practice points."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import re
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt275_wing_exposure as train
from . import tt276_active_cells as active
from . import tt273_cell_opponent as opponent
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_arm_clearance import ArmClearance
from .tt29_endurance import audit
from .tt29_rally_physics import measured_launches
from .tt31_curriculum import card
from .tt31_ready import centered
from .tt120_native_continuation import ContinuePlayer

ROOT=Path('artifacts/tt278_fresh_cell_transfer')
PLAN,RESULT,WITNESS=ROOT/'protocol.json',ROOT/'results.json',ROOT/'native-witness.json'
BANKS={'before':train.SOURCE,'after':train.OUT}
GAME=train.GAME
SEED=278021226
N=16
# Standard TT31's 480 measured openings are already all present in earlier
# plan/candidate manifests. Use the established TT200 10%-of-width extension
# on each coordinate, without screening the newly drawn shots in physics.
KEYS=('pos_x','pos_y','pos_z','vel_x','vel_y','vel_z')
BASE_LOW=np.array([-.45,-1.9,.15,-1.70,2.75,-.40])
BASE_HIGH=np.array([.45,-.55,.68,1.70,6.50,3.])
MARGIN=.10*(BASE_HIGH-BASE_LOW)


def historical_paths():
    label=re.compile(r'^tt(\d+)(?:_|$)')
    for folder in sorted(Path('artifacts').iterdir()):
        m=label.match(folder.name)
        if not m or int(m[1])>277 or not folder.is_dir():
            continue
        files=[f for f in folder.rglob('*.json') if f.is_file() and
              ('protocol' in f.stem or f.name=='design.json' or f.stem.endswith('-plan') or f.name=='plan.json')]
        yield from sorted(files)


def records(value):
    if isinstance(value,list):
        for r in value:
            yield from records(r)
    elif isinstance(value,dict):
        if isinstance(value.get('id',value.get('release')),int):
            yield value
        for sub in value.values():
            if isinstance(sub,(dict,list)):
                yield from records(sub)


def seal():
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        return checked()
    practice=_read(train.OUT)
    old=_read(train.PLAN)
    if len(practice['rows'])!=40 or practice['cards']!=old['practice']:
        raise ValueError('Need the exactly attained 40-point TT275 checkpoint')
    d275=_read(train.DESIGN)
    candidate_ids={item['card']['id'] for options in d275['pools'].values() for item in options}
    histories=dict((str(f),_hash(f)) for f in historical_paths())
    denied=set(candidate_ids)|set(_read(opponent.ATLAS)['source_releases'])
    seeds=set()
    shots=measured_launches(train.FEEDS)
    for source in histories:
        for r in records(_read(Path(source))):
            i=r.get('id',r.get('release'))
            if i in shots:
                denied.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    denied.update(c['id'] for c in practice['cards'])
    def measured(i):
        return tuple(v for k,v in sorted(shots[i].items()) if k != 'id')
    seen = {measured(i) for i in denied if i in shots}
    pool=[]
    for ident,r in sorted(shots.items()):
        measured_axes=np.array([r[k] for k in KEYS])
        if not np.all((measured_axes>BASE_LOW-MARGIN)&(measured_axes<BASE_HIGH+MARGIN)):
            continue
        vector=measured(ident)
        if ident not in denied and vector not in seen:
            pool.append(ident); seen.add(vector)
    rng=np.random.default_rng(SEED)
    choices=rng.choice(pool,N,replace=False); strata=rng.permutation(np.repeat(opponent.STRATA,N//len(opponent.STRATA)))
    if len(set(choices)&candidate_ids) or len({measured(i) for i in choices})!=len(choices):
        raise ValueError('Unfresh measurement in assessment')
    def next_seed():
        while (k:=int(rng.integers(1,2**30))) in seeds:
            continue
        seeds.add(k)
        return k
    cards=[dict(card(int(i),'full',j,next_seed()), atlas_stratum=str(s),opening='random',profile='reach',
                reply_seed=next_seed()) for j,(i,s) in enumerate(zip(choices,strata,strict=True))]
    files=(train.DESIGN,train.PLAN,train.FEEDS,*BANKS.values(), *[train.prior.previous.trial.inner.stock.weights(f) for f in BANKS.values()],
           Path(opponent.__file__), Path(active.__file__), opponent.ATLAS,opponent.ROUTES,*opponent.OFFER_SOURCES)
    p=dict(schema='tt278-fresh-balanced-stock-cells-before-after40-v1', seed=SEED, cap=240, assessment=cards,
           inputs={str(f):_hash(f) for f in files}, exclusion_manifests=histories,
           candidate_ids_sorted=sorted(candidate_ids), excluded_recorded_release_ids=sorted(denied),
           eligible_distinct_after_exclusions=len(pool),
           measured_axis_fields=KEYS, measurement_limits=np.stack((BASE_LOW-MARGIN,BASE_HIGH+MARGIN)).tolist(),
           protocol='All sixteen measured releases in each role, with original physical arm, only ordinary public RGB/encoders. '
                    'Fresh roster selected uniformly from the TT200-style extension of the old measurement bounds, excluding every '
                    'planned TT275 practice/probe candidate and historical plan/qualification IDs and exact measured fingerprints. '
                    'No simulated preview or outcome/cell/score scouting. Each opening stratum occurs four times in random order. '
                    'A later reply is an independent proposal stream. Record all full natural points or the original cap and all failed proposals. '
                    'Banks are frozen exact before and after forty verified physical practice points. Same moving forearm for both.')
    _write(PLAN,p)
    print('posted',len(denied),len(pool),[(c['id'],c['atlas_stratum']) for c in cards],flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=expected for f,expected in p['inputs'].items()):
        raise ValueError('Fresh comparison changed physical arm, tape or bank')
    return p


def play(role):
    p=checked(); source=BANKS[role]; out=ROOT/(role+'.json.gz')
    args=Namespace(n=len(p['assessment']),mode='frozen',deck='assessment',cap=p['cap'],feeds=train.FEEDS,resume=out.exists())
    engine=GAME.prior.mpc.play; signature=_read(source)['rows'][-1]['memory']['after']
    def shadow(*a,**kw):
        arena=a[0]; trace=active.Trace(arena)
        with patch.object(arena,'_contacts',trace.capture):
            r=engine(*a,**kw)
        if r['memory']['before']!=signature or r['memory']['after']!=signature:
            raise ValueError('A frozen generalization bank changed')
        r['tt278']=trace.result(r['placements'],r['events'])
        return r
    with patch.object(GAME,'full',opponent),patch.object(GAME.prior.mpc,'play',shadow):
        GAME.evaluate(args,source,PLAN,out,'full',ContinuePlayer)


def tally(rows):
    own=[r['score']['learner'] for r in rows]; rival=[r['score']['opponent'] for r in rows]
    offered=defaultdict(Counter); paths=defaultdict(set); fields=defaultdict(Counter); attempts=Counter()
    flight_cells, hit_cells = defaultdict(Counter), defaultdict(Counter)
    proposals_by_kind, selected_by_open_context = defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        ident=r['shot']['id']; rr=r['placements']['requested']; physical={x['leg']:x for x in r['tt278']}
        for req in rr:
            j=req['leg']; final=rr[j+1]['time_s'] if j+1<len(rr) else np.inf
            candidate=[p for p in r['tt243']['far_plan'] if p['leg']==j]; traces=[q for p in candidate for q in p['portfolio_checks']]
            attempts['receptions']+=1; attempts['drawn_proposals']+=len(req['portfolio']); attempts['tested_unique_options']+=len({q['rank'] for q in traces})
            context=selected_by_open_context['opening' if not j else 'later']
            context[req['selected_sector'] or 'no_commit']+=1
            for g in req['portfolio']:
                province='cell' if 'cell' in g else g['sector']
                sub=proposals_by_kind[province]; sub['drawn']+=1
                tested = [q for q in traces if q['rank']==g['rank']]
                sub['tried_unique']+=bool(tested)
                sub['selected']+=g['rank']==req['selected_index']
                sub['not_selected_after_tests']+=bool(tested and g['rank']!=req['selected_index'])
                sub['delivered_after_select']+=g['rank']==req['selected_index'] and j in physical
            attempts['never_tested_proposals']+=len(req['portfolio'])-len({q['rank'] for q in traces})
            attempts['tested_then_abandoned_proposals']+=sum(k!=req['selected_index'] for k in {q['rank'] for q in traces})
            attempts['checked_planning_trials']+=len(traces); attempts['checked_trials_failed']+=sum(not t['accepted'] for t in traces)
            attempts['no_committed_proposal']+=req['selected_index'] is None
            eligible=any(e['kind']=='legal_return' and e['side']==1 and req['time_s']<=e['time']<final for e in r['events'])
            attempts['legal_far_feeds']+=eligible; attempts['far_no_delivery_on_legal_feed']+=eligible and j not in physical
            attempts['committed_but_no_legal_delivery']+=req['selected_index'] is not None and j not in physical
            attempts['no_legal_far_feed']+=not eligible
        for o in r['tt278']:
            kind=o['proof_kind']; selection=o['selection'] or {}; cell_label=selection.get('sector','unplanned')
            for g in (offered[cell_label],fields[kind]):
                g['offers']+=1;g['touched']+=o['touching'];g['paid']+=o['paid'];g['first']+=o['leg']==0
            if o['exact_new_cell']:
                paths[tuple(o['exact_new_cell']['cell'])].add(ident)
            for c in {tuple(q['cell']) for q in o['all_independent_cells']}:
                q = flight_cells[','.join(map(str,c))]
                q['observed_flights']+=1; q['ultimately_paid']+=o['paid']
            if o['native_contact'] is not None:
                c=','.join(map(str,opponent.cell(o['native_contact']['ball'])))
                hit_cells[c]['native_touches']+=1; hit_cells[c]['paid_touch']+=o['paid']
    return dict(own=own,far=rival,own_total=sum(own),far_total=sum(rival),median=float(np.median(own)),
                zeros=own.count(0),at_least={str(x):sum(i>=x for i in own) for x in (5,15,30,100)},best=max(own),
                all_actual_selected=dict(offered), actual_proof_counts=dict(fields),
                exact_actual_cell_launches={','.join(map(str,k)):sorted(v) for k,v in paths.items()},
                exact_same_gate_actual_flight_cells=dict(flight_cells), native_touch_cells=dict(hit_cells),
                proposal_accounting_by_type=dict(proposals_by_kind),
                selected_by_open_context=dict(selected_by_open_context),
                all_proposals=dict(attempts), cpu_s=sum(r['runtime_cpu_s'] for r in rows))


def pairs(a,b):
    bins=defaultdict(Counter); common=[]
    for ra,rb in zip(a,b,strict=True):
        left={active.fingerprint(r):r for r in ra['placements']['delivered']}
        for o in rb['placements']['delivered']:
            if (old:=left.get(active.fingerprint(o))) is None:
                continue
            k=f'{int(old["near_landed"])}_to_{int(o["near_landed"])}'; loc=o['selected_sector'] or 'unknown'; opening=not o['leg'] and not old['leg']
            bins['all'][k]+=1; bins['first' if opening else 'later'][k]+=1; bins[loc][k]+=1
            common.append(dict(release=ra['shot']['id'],leg_before=old['leg'],leg_after=o['leg'],selected=loc,
                               opening=opening,transition=k,identity=active.fingerprint(o)))
    return dict(counts=dict(bins),arrivals=common)


def report():
    p=checked(); d={role:_read(ROOT/(role+'.json.gz')) for role in BANKS}
    if any(v['cards']!=p['assessment'] or len(v['rows'])!=len(p['assessment']) for v in d.values()):
        raise ValueError('Wait for both complete assigned panels')
    rows=[v['rows'] for v in d.values()]; exact=pairs(*rows)
    own=np.asarray([[r['score']['learner'] for r in rs] for rs in rows]); diff=own[1]-own[0]
    rng=np.random.default_rng(SEED+52)
    memberships=[np.flatnonzero([c['atlas_stratum']==k for c in p['assessment']]) for k in opponent.STRATA]
    sampled=np.concatenate([rng.choice(i,size=(10000,len(i)),replace=True) for i in memberships],axis=1)
    boot=diff[sampled].mean(axis=1)
    _write(RESULT,dict(plan=_hash(PLAN),roles={k:tally(v['rows']) for k,v in d.items()},exact_same_incoming=exact,
                paired_whole_points=dict(delta=diff.tolist(),wins=int(sum(diff>0)),losses=int(sum(diff<0)),ties=int(sum(diff==0)),
                                         mean=float(diff.mean()),mean_release_bootstrap95=np.quantile(boot,[.025,.975]).tolist())))


def replay_record(role, doc, r):
    with centered(doc['ready']),closing(opponent.arena()) as arm,closing(opponent.arena(detail='cad')) as cad:
        c=r['placements']['card']; arm.launch(r['shot'],card=c);arm.partner.reset(seed=c['seed'])
        arm.sample_clearance(True);arm._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model));trace=active.Trace(arm)
        with patch.object(arm,'_contacts',trace.capture):
            for ctl in r['actions']:
                arm.exchange(ctl,np.zeros(5))
        pos=arm.point_placements(); q=trace.result(pos,arm.events)
        if digest_json([pos,arm.events,audit(arm.events,opening_side=1),q])!=digest_json([r['placements'],r['events'],r['score'],r['tt278']]):
            raise ValueError('Fresh active exact native witness diverged')
        return dict(role=role,release=c['id'],score=r['score'],clearance=arm.clearance_result(),controls=len(r['actions']),
                    native_sha256=digest_json(arm.events))


def verify_high():
    check=checked(); doc=_read(ROOT/'after.json.gz')
    if len(doc['rows'])!=len(check['assessment']):
        raise ValueError('Wait for the complete post-training panel')
    found=next(((r,q) for r in doc['rows'] for q in r['tt278'] if q['paid'] and q['exact_new_cell']
                and q['exact_new_cell']['state'][3]>=1.25),None)
    out=ROOT/'high-native-witness.json'
    if found is None:
        _write(out,dict(plan=_hash(PLAN),high_paid_witness=None))
        return
    r,q=found
    print('Independent high witness',r['shot']['id'],q['leg'],len(r['actions']),flush=True)
    receipt=replay_record('after',doc,r)
    _write(out,dict(plan=_hash(PLAN),high_paid_witness=q,whole_point=receipt))

def verify():
    p=checked(); docs={r:_read(ROOT/(r+'.json.gz')) for r in BANKS}; report_doc=_read(RESULT)
    changed=next((q for q in report_doc['exact_same_incoming']['arrivals'] if q['transition']=='0_to_1' and
                  (q['selected'] in ('left','right') or q['selected'].startswith('cell:'))), None)
    if changed:
        release=changed['release']; selected=[(r,next(x for x in v['rows'] if x['shot']['id']==release)) for r,v in docs.items()]
    else:
        prepare=docs['after']['rows']; selected=[('after',max(prepare,key=lambda x:x['score']['learner']))]
    out=[replay_record(role,docs[role],r) for role,r in selected]
    _write(WITNESS,dict(plan=_hash(PLAN),matched_novel_gain=changed,witnesses=out))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal',*BANKS,'report','verify','verify-high'));v=cli.parse_args()
    if v.stage=='seal':seal()
    elif v.stage=='report':report()
    elif v.stage=='verify':verify()
    elif v.stage=='verify-high':verify_high()
    else:play(v.stage)
