"""Audit the complete normal-game tapes without feeding data to the policy."""

from argparse import ArgumentParser
from collections import Counter

import numpy as np

from . import tt141_optical_play as play
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt29_partner import CARRIAGE
from .tt37_opponent import draw
from .tt37_opponent_audit import CourtClearance, contact_observer, guarded, verify_clearance
from .tt4_transfer_trial import _hash, _read, _write
from .tt75_forward_report import metrics

MODES=('stock','fixed','dense')
SUMMARY=play.ROOT/'whole-report.json'
PROOF=play.ROOT/'native-verification.json'


def files():
    return {k:play.ROOT/f'{k}.json.gz' for k in MODES}


def load(*,partial):
    plan=play.checked(); expected=plan['practice']; docs={}
    for k,f in files().items():
        if not f.exists() and partial:
            continue
        d=_read(f); docs[k]=d
        if d['cards']!=expected or d['plan_sha256']!=_hash(play.PLAN) or d.get('fusion_mode',k if partial else None)!=k:
            raise ValueError('A physical docket changed')
        if not partial and (not d['complete'] or len(d['rows'])!=len(expected)):
            raise ValueError('Do not judge the whole comparison until it is complete')
        for c,r in zip(expected[:len(d['rows'])],d['rows'],strict=True):
            if digest_json(audit(r['events'],opening_side=1))!=digest_json(r['score']):
                raise ValueError('Stored score disagrees with actual native referee log')
            target=r['placements']['requested']
            if any(s['target']!=list(draw(c,i,'random',None)[0]) or s['draw']!='random' for i,s in enumerate(target)):
                raise ValueError('Stored physical opponent draw was changed')
            if k!='stock' and not all(r['hybrid_observation'][a] for a in ('same_motor_step','same_prior_memory')):
                raise ValueError('Forward wrapper changed the motor policy interface')
    if not partial:
        chosen={d['carry_sha256'] for d in docs.values()}
        if len(chosen)!=1 or not all(d['mode']=='frozen' for d in docs.values()):
            raise ValueError('Different initial or adapted motor banks')
    return docs


def change(a,b):
    fork=next((i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
    if fork is None:
        if a['actions']!=b['actions'] or digest_json(a['events'])!=digest_json(b['events']):
            raise ValueError('Equal action prefixes terminated differently')
        return dict(clock=None,shared_events=True)
    now=fork/60
    ea,eb=tuple([e for e in r['events'] if e['time']<=now+1.e-8] for r in (a,b))
    same=digest_json(ea)==digest_json(eb)
    if not same:
        raise ValueError('Physical arms changed before a different command was issued')
    def admitted(r):
        return [d for d in r['placements']['delivered'] if d['far_contact'] is not None and d['far_contact']['time']<=now+1.e-8]
    others=list(zip(admitted(a),admitted(b),strict=True))
    sametime=({n['tick']:n.get('p') for n in a['searches'] if n['tick']<=fork},
              {n['tick']:n.get('p') for n in b['searches'] if n['tick']<=fork})
    ticks=set(sametime[0])&set(sametime[1])
    if not all(sametime[0][k]==sametime[1][k] for k in ticks):
        raise ValueError('Paired raw motor optical position changed before first different command')
    matched=None
    prior_landed=None
    reply_heights=None
    departure_velocity=None
    if others:
        x,y=others[-1]
        if (x['leg']==y['leg'] and x['far_contact']==y['far_contact']
                and x['near_bounce'] is not None and x['near_bounce']==y['near_bounce']):
            matched=x['leg'];prior_landed=[bool(x['near_landed']),bool(y['near_landed'])]
            def own_separation(r,d):
                if d.get('near_contact') is None:return None
                t=d['near_contact']['time']
                return next((e['velocity'] for e in r['events'] if e['kind']=='separation' and
                            e.get('collider')=='learner_racket' and t<=e['time']<=t+.05),None)
            departure_velocity=[own_separation(a,x),own_separation(b,y)]
            ia=matched+1
            other=[r['placements']['delivered'][ia] if len(r['placements']['delivered'])>ia else {} for r in (a,b)]
            if all(d.get('receive_line') is not None for d in other):
                reply_heights=[v['receive_line']['xyz'][2] for v in other]
    return dict(clock=fork,shared_events=same,equal_raw_optical_search_positions=len(ticks),
                matched_first_changed_offer=matched,paid_matched_offer=prior_landed,
                separation_velocity_m_s=departure_velocity,
                actual_following_receive_crossing_height_m=reply_heights)


def report(*,partial):
    docs=load(partial=partial)
    summary={}; contrasts={}
    for mode,d in docs.items():
        rows=d['rows']; val=metrics(rows)
        val.update(assigned=len(d['cards']),complete=bool(d.get('complete',False)),
            per_release=[dict(id=c['id'],returns=r['score']['learner'],opponent_goals=len(r['placements']['requested']))
                         for c,r in zip(d['cards'][:len(rows)],rows,strict=True)],
            elapsed_segments=d.get('elapsed_segments',[]))
        if mode!='stock':
            sensor=[r['hybrid_observation'] for r in rows]
            val['observer']=dict(center_counts=sum(o['valid_stereo'] for o in sensor),
                camera_calls=sum(o['camera_calls'] for o in sensor),
                cpu_seconds=sum(o['camera_cpu_seconds']+o['fit_cpu_seconds'] for o in sensor),
                search_starts=sum(len(r['searches']) for r in rows),
                source_by_search=dict(Counter(o['decisions'][s['tick']]['source'] for r,o in zip(rows,sensor,strict=True) for s in r['searches'])))
        summary[mode]=val
    for a,b in (('fixed','stock'),('dense','stock'),('fixed','dense')):
        if a not in docs or b not in docs:continue
        common=list(zip(docs[a]['rows'],docs[b]['rows']))
        ds=[x['score']['learner']-y['score']['learner'] for x,y in common]
        contrasts[f'{a}_minus_{b}']=dict(paired_completed=len(common),return_deltas=ds,
            wins=sum(v>0 for v in ds),losses=sum(v<0 for v in ds),ties=sum(v==0 for v in ds),
            first_action_changes=[change(x,y) for x,y in common])
    _write(SUMMARY,dict(protocol_sha256=_hash(play.PLAN),evidence={k:_hash(files()[k]) for k in docs},
                      complete_set=set(docs)==set(MODES) and all(d.get('complete',False) for d in docs.values()),
                      physical=summary,contrasts=contrasts))
    print({k:[d['returns'] for d in s['per_release']] for k,s in summary.items()},flush=True)


def replay():
    docs=load(partial=False); proofs=[]
    ready=docs['stock']['ready']; mp=play.MP
    with play.T80.enabled(cameras=False),mp.centered(ready):
        live=mp.arena(width=64,height=48); cad=mp.arena(width=64,height=48,detail='cad')
        clear=CourtClearance(cad.model,articulated=True)
        try:
            for mode in MODES:
                d=docs[mode];i=int(np.argmax([r['score']['learner'] for r in d['rows']]))
                c,r=d['cards'][i],d['rows'][i]
                live.launch(r['shot'],card=c);live.partner.reset(seed=c['seed']);guarded(live,clear)
                real_contacts=[]
                with contact_observer(live,real_contacts):
                    for u in r['actions']:
                        live.exchange(u,mp.FAR_COMMAND)
                replayed=(live.events,live.point_placements(),audit(live.events,opening_side=1))
                hashes=[digest_json(x) for x in replayed]
                if hashes != [digest_json(r[k]) for k in ('events','placements','score')]:
                    raise ValueError('Independent action-only native replay differs')
                verify_clearance(live); result=live.clearance_result()
                if result['penetration_samples']:
                    raise ValueError('A native body had a CAD penetration')
                if len(real_contacts)!=sum(e['kind']=='contact' for e in live.events):
                    raise ValueError('A referee racket event lacked a native blade contact')
                if any((r['side']==-1)!=(r['player']==CARRIAGE) for r in real_contacts):
                    raise ValueError('A racket impact did not come from the assigned physical body')
                proofs.append(dict(mode=mode,id=c['id'],returns=r['score']['learner'],source_sha256=_hash(files()[mode]),
                    exact_event_request_score_sha256=hashes,solver_contacts=real_contacts,cad=result,
                    requests=live.point_placements()['requested']))
                _write(PROOF,dict(plan=_hash(play.PLAN),scope='Best completed point per condition. Original physical fixture, exact stock narrow CAD at every native solver step, and command-only replay with the original live opponent.',rows=proofs))
                print(mode,c['id'],'CAD replay',result,flush=True)
        finally:
            cad.close();live.close()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--replay',action='store_true')
    a=p.parse_args()
    if a.replay:replay()
    else:report(partial=a.partial)
