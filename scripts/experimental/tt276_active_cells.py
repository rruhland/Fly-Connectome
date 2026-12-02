"""Frozen, complete moving-arm pilot on TT273's witnessed-cell reactive law."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt268_wing_confirmation as base
from . import tt273_cell_opponent as opponent
from . import tt273_cell_commission as commission
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_arm_clearance import ArmClearance
from .tt29_endurance import audit
from .tt31_ready import centered
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt276_active_cells')
PLAN, REPORT, NATIVE = ROOT/'protocol.json', ROOT/'results.json', ROOT/'native-witnesses.json'
SEED=276021226
BANKS=base.BANKS
GAME=base.GAME


def seal():
    history=base.checked()
    rng=np.random.default_rng(SEED)
    pick=np.sort(rng.choice(len(history['assessment']),8,replace=False))
    groups=rng.permutation(np.repeat(opponent.STRATA,2))
    cards=[dict(history['assessment'][i], atlas_stratum=str(k)) for i,k in zip(pick,groups,strict=True)]
    files=(base.PLAN,*(base.ROOT/(r+'.json.gz') for r in BANKS), *BANKS.values(),
           *[base.previous.trial.inner.stock.weights(v) for v in BANKS.values()],Path(opponent.__file__),
           opponent.ATLAS,opponent.ROUTES,*opponent.OFFER_SOURCES)
    p=dict(schema='tt276-active-timed-fixed-stock-cell-transfer-v1', cap=240, assessment=cards, seed=SEED,
           inputs={str(f):_hash(f) for f in files},
           scope='Eight outcome-blind TT268 positions. The original measured releases, opening seeds and reply '
                 'seeds are retained so matching frozen TT263 results are already observed. Assign two '
                 'unfiltered starts per opening cell stratum and all following receptions draw randomly. '
                 'Keep all sixteen completed natural points. Two frozen attained banks use only ordinary '
                 'public viewer/encoder controls. No arm enrichment or simulated target input. Observer-only '
                 'native paths score real touchdown, CAD witness same cell, measured touch, and incumbent fallback separately.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError('Hold the active cell comparison assignment fixed')
    _write(PLAN,p)
    print('sealed',[(c['id'],c['atlas_stratum']) for c in cards],flush=True)
    return p


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=digest for f,digest in p['inputs'].items()):
        raise ValueError('Active pilot pinned input changed')
    return p


class Trace:
    def __init__(self, a):
        self.arena=a
        self.original=a._contacts
        self.paths=defaultdict(list)

    def capture(self, incoming):
        a=self.arena
        before=a._last_hitter==-1 and a._received_bounce
        k=a.rival_returns
        self.original(incoming)
        if before or (a._last_hitter==-1 and a._received_bounce):
            self.paths[k if before else a.rival_returns].append([float(a.data.time),*a.ball,*a.velocity,*a.spin])

    def result(self, placements, events):
        out=[]
        for r in placements['delivered']:
            ix=r['leg']; inbound=np.asarray(self.paths[ix+1],dtype=float).reshape(-1,10)
            target=r['selected_target']; hit=r['near_contact']; bounce=r['near_bounce']; far=r['far_contact']
            request=placements['requested'][ix]; selected=next((c for c in request['portfolio'] if c['rank']==request['selected_index']),None)
            if selected and request['commit_time_s']>=far['time']:
                raise ValueError('Selected after a native powered stroke')
            if not np.allclose(inbound[0,:4], [bounce['time'],*bounce['ball']], atol=1e-8,rtol=0.):
                raise ValueError('Native path does not match received bounce')
            stop=hit['time'] if hit else np.inf
            path=inbound[inbound[:,0]<stop-1e-9].copy()
            if not hit and events[-1]['kind']=='point' and events[-1]['reason'] in ('floor','fixture_contact','second_bounce','table_side'):
                path=path[path[:,0]<events[-1]['time']-1e-9]
            depart=next(e for e in events if e['kind']=='separation' and e.get('collider')=='rival_racket'
                        and far['time']<=e['time']<=bounce['time'])
            path[:,0]-=depart['time']
            new=selected is not None and 'cell' in selected
            proof=opponent.atlas().screen(path,selected['cell'],target) if new else None
            physical=opponent.atlas().screen(path,selected['cell']) if new else None
            at_touch=bool(hit and len(path) and new and opponent.cell(path[-1,1:4])==opponent.cell(hit['ball'])==tuple(selected['cell']))
            touched_kind=('new_exact_path' if proof else 'new_timed_path' if physical else 'new_cell_native_touch' if at_touch else
                          'new_touch_censored' if new and hit else 'new_unresolved' if new else 'tt263_fallback' if selected else 'unplanned')
            actual=opponent.atlas().scan(path)
            out.append(dict(leg=ix, first_stratum=request['portfolio'][0]['stratum'],selection=selected,
                         proof_kind=touched_kind,exact_new_cell=proof,physical_new_cell=physical,
                         all_independent_cells=actual, same_cell_touch=at_touch, touching=hit is not None,
                         paid=r['near_landed'],native_contact=hit,native_bounce=bounce['location'],
                         pre_touch=path[-1,1:7].tolist() if len(path) else None))
        return out


def play(role):
    p=checked(); out=ROOT/(role+'.json.gz')
    if out.exists() and len(_read(out)['rows'])==len(p['assessment']):
        return
    args=Namespace(n=len(p['assessment']), mode='frozen', deck='assessment', cap=p['cap'],
                   feeds=base.previous.FEEDS, resume=out.exists())
    engine=GAME.prior.mpc.play
    bank_hash=_read(BANKS[role])['rows'][-1]['memory']['after']

    def tapped(*a0,**kw):
        arm=a0[0]
        signal=Trace(arm)
        with patch.object(arm,'_contacts',signal.capture):
            row=engine(*a0,**kw)
        if row['memory']['before']!=bank_hash or row['memory']['after']!=bank_hash:
            raise ValueError('Frozen bank changed while observing novel cell flights')
        row['tt276']=signal.result(row['placements'],row['events'])
        return row

    with patch.object(GAME,'full',opponent), patch.object(GAME.prior.mpc,'play',tapped):
        GAME.evaluate(args,BANKS[role],PLAN,out,'full',ContinuePlayer)


def fingerprint(o):
    return digest_json([o['far_contact'],o['near_bounce']])


def report():
    p=checked(); result={}; docs={}
    earlier_flights=set(commission.scan_archives((*opponent.OFFER_SOURCES,commission.prior.OUT)))
    for role in BANKS:
        d=docs[role]=_read(ROOT/(role+'.json.gz'))
        if d['cards']!=p['assessment'] or len(d['rows'])!=len(p['assessment']):
            raise ValueError('Complete all actual paired points first')
        old=_read(base.ROOT/(role+'.json.gz'))
        prior={r['shot']['id']:r for r in old['rows']}
        physical=defaultdict(Counter); lanes=defaultdict(Counter); examples=[]; scores=[]; old_scores=[]; same=[]
        requests = Counter(); search_failures=Counter(); intended=defaultdict(set)
        proven_paid=defaultdict(set)
        old_touch_cells={opponent.cell(q['near_contact']['ball']) for r in old['rows'] for q in r['placements']['delivered']
                         if q['near_contact'] is not None}
        for r in d['rows']:
            ident=r['shot']['id']; old_r=prior[ident]
            score=r['score']; scores.append([score['learner'],score['opponent']]); old_scores.append([old_r['score']['learner'],old_r['score']['opponent']]);
            same.append(dict(release=ident, exact_original_native_events=r['events']==old_r['events'],
                      old_return=old_scores[-1],new_return=scores[-1],
                      actual_identical_offers=len({fingerprint(x) for x in r['placements']['delivered']}&
                                                   {fingerprint(x) for x in old_r['placements']['delivered']})))
            for req in r['placements']['requested']:
                requests['all_draws']+=1
                requests['cell_attempted_commit']+=bool(req['selected_sector'] and req['selected_sector'].startswith('cell:'))
                requests['tt263_fallback_commit']+=bool(req['selected_sector'] and not req['selected_sector'].startswith('cell:'))
                requests['no_commit']+=req['selected_sector'] is None
            for p0 in r['tt243']['far_plan']:
                for step in p0['portfolio_checks']:
                    if step['sector'].startswith('cell:'):
                        search_failures['cell_searches']+=1;search_failures['cell_search_failure']+=not step['accepted']
            for q0 in r['tt276']:
                q=q0.copy()
                for count in (physical[q['proof_kind']],lanes[(q['selection'] or {}).get('sector','unplanned')]):
                    count['offered']+=1; count['touched']+=q['touching']; count['paid']+=q['paid']
                if q['selection'] and 'cell' in q['selection']:
                    cell_key=tuple(q['selection']['cell']); intended[cell_key].add(ident)
                    q['genuine_beyond_prior_exact_paths']=cell_key not in earlier_flights
                    q['also_beyond_recorded_TT268_touch_cells']=cell_key not in old_touch_cells
                    if q['paid'] and q['proof_kind'] in ('new_exact_path','new_timed_path','new_cell_native_touch') and q['genuine_beyond_prior_exact_paths']:
                        proven_paid[cell_key].add(ident)
                    examples.append(dict(release=ident,**q))
        result[role]=dict(scores=scores, old_same_roster_scores=old_scores, point_pairs=same, physical=dict(physical),
                          selected=dict(lanes), cell_offers_examples=examples, requests=dict(requests),
                          candidate_searches=dict(search_failures), offered_cell_count=len(intended),
                          truly_new_paid_cells=[dict(cell=list(k),releases=sorted(v)) for k,v in sorted(proven_paid.items())],
                          source_sha256=_hash(ROOT/(role+'.json.gz')), cpu_s=sum(r['runtime_cpu_s'] for r in d['rows']))
    matches=defaultdict(Counter)
    for a,b in zip(*(docs[q]['rows'] for q in BANKS),strict=True):
        start={fingerprint(x):x for x in a['placements']['delivered']}
        for x in b['placements']['delivered']:
            if (y:=start.get(fingerprint(x))) is not None:
                label='new_cell' if x['selected_sector'] and x['selected_sector'].startswith('cell:') else 'fallback'
                matches[label][f'{int(y["near_landed"])}_to_{int(x["near_landed"])}']+=1
    _write(REPORT,dict(protocol_sha256=_hash(PLAN),roles=result,exact_same_arrival=dict(matches)))


def verify():
    p=checked(); witnesses=[]
    for role in BANKS:
        d=_read(ROOT/(role+'.json.gz'))
        if len(d['rows'])!=len(p['assessment']):
            raise ValueError('Only witness a finished blind panel')
        sample=next((r for r in d['rows'] if any(q['paid'] and q['proof_kind'] in
                ('new_exact_path','new_timed_path','new_cell_native_touch') for q in r['tt276'])),None)
        if sample is None:
            continue
        card=sample['placements']['card']; t=sample['tt276']
        with centered(d['ready']), closing(opponent.arena()) as a, closing(opponent.arena(detail='cad')) as cad:
            a.launch(sample['shot'],card=card);a.partner.reset(seed=card['seed'])
            a.sample_clearance(True);a._cad_reader=(ArmClearance(cad.model,tolerance=0.),mujoco.MjData(cad.model))
            trace=Trace(a)
            with patch.object(a,'_contacts',trace.capture):
                for cmd in sample['actions']:
                    a.exchange(cmd,np.zeros(5))
            pos=a.point_placements(); proof=trace.result(pos,a.events)
            if digest_json([pos,a.events,audit(a.events,opening_side=1),proof]) != digest_json([sample['placements'],sample['events'],sample['score'],t]):
                raise ValueError('Independent exact native action witness divergence')
            witnesses.append(dict(role=role,card=card,clearance=a.clearance_result(),
                                  exact_action_count=len(sample['actions']),event_sha256=digest_json(a.events),
                                  genuine_new_paid=[q for q in proof if q['paid'] and q['proof_kind'] in
                                                     ('new_exact_path','new_timed_path','new_cell_native_touch')]))
    _write(NATIVE,dict(protocol_sha256=_hash(PLAN),witnesses=witnesses))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal',*BANKS,'report','verify'));v=p.parse_args()
    if v.stage=='seal': seal()
    elif v.stage=='report':report()
    elif v.stage=='verify':verify()
    else:play(v.stage)
