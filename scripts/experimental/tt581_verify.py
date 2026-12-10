"""Recount matched earned answers and independently reissue the new physical reply."""
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

from . import tt581_emergency_reply as T,tt462_streak_witness as W
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def report():
    p=T.check();rows=[];matched=[];protected=[];attempts=[]
    for c in p['development']:
        f=T.ROOT/f"development-{c['index']:02}.json.gz";z=_read(f)
        if z['protocol']!=_hash(T.PLAN):raise ValueError('Wrong actual opponent trial')
        old=T.source(c);new=z['point'];m=T.matched(old,new)
        if m!=z['matched']:raise ValueError('Paired public/native prefix audit differs')
        matches=[v for v in m if v['exact']];matched.extend(dict(id=c['id'],**v)for v in matches)
        a=[v for v in z['audit']if v['mode']=='tt581_final_emergency'];attempts.extend(dict(id=c['id'],**v)for v in a)
        out=dict(id=c['id'],group=c['group'],source=str(f),before=dict(legal=len(T.paid(old)),powered=sum(v['powered']for v in T.paid(old))),
            after=dict(legal=len(T.paid(new)),powered=sum(v['powered']for v in T.paid(new))),
            matched=m,unchanged=z['unchanged'],attempts=a,
            maximum_far_speed=z['maximum_far_speed'],maximum_far_force=z['maximum_far_force'])
        rows.append(out)
        if c['group'].startswith('protected'):protected.append(out)
    gains=[v for v in matched if not v['old_answer']and v['new_answer']]
    losses=[v for v in matched if v['old_answer']and not v['new_answer']]
    advance=len(gains)>=2 and not losses and all(all(z['unchanged'].values())for z in protected)
    clocks=_read(T.ROOT/'clock.json');sentinel=_read(T.ROOT/'stock-sentinel.json.gz')
    r=dict(protocol=_hash(T.PLAN),rows=rows,matched=dict(n=len(matched),old_answered=sum(v['old_answer']for v in matched),
        new_answered=sum(v['new_answer']for v in matched),new_gains=gains,lost_replies=losses),
        protected=dict(points=len(protected),eligible_old=sum(v['before']['legal']for v in protected),
            old_answered=sum(v['before']['powered']for v in protected),
            bit_exact_points=sum(all(v['unchanged'].values())for v in protected)),
        attempts=attempts,advance=advance,reserved_known_opened=False,new_reliability_course_opened=False,
        stock_sentinel_exact=sentinel['match'],cpu_s=clocks['cpu_s'],wall_s=clocks['wall_s'],
        controls=len(sentinel['record']['actions'])+sum(len(_read(Path(v['source']))['point']['actions'])for v in rows),
        interpretation='The pilot is deliberately enriched with8knownunansweredearnedshots and4paidprotectedpoints. '
            'Its64exactpairednearawardsarenotafreshpopulationdenominator. One exactnewphysicalanswerdoesnot '
            'satisfythepredeclared2rescuegate, so3additionalknownmissesremainunopenedandnonewreliabilitycohort '
            'isrun. Do not replaceTT478orstatea99percentpopulationimprovement. Theglobalhistorical624/635 '
            'isnotrecalculatedbyinsertingtheseoutcome-selectedcounterfactuals.')
    _write(T.ROOT/'results.json',r);return r


def verify():
    p=T.check();r=report();S=T.prior.A.S;os.sched_setaffinity(0,{1});cpu,wall=process_time(),perf_counter()
    ready=_read(S.C.NEAR.source.PLAN)['ready'];proof=[]
    with(S.C.speed.fast_court(),W.court(ready)as(a,cad),patch.object(S.M.C.core,'draw',T.prior.A.DRAW)):
        c=p['development'][0];old=T.source(c);z=_read(T.ROOT/f"development-{c['index']:02}.json.gz")
        with T.ORIGINAL([]):
            q=W.replay_point(a,cad,old,'tt478-original');W.validate_record(q,old,old['opening_count'])
        if not q['clearance']['clear']:raise ValueError('Original physical clearance fails')
        proof.append(dict(role='original',replay=q))
        log=[]
        with T.enabled(log):
            q=W.replay_point(a,cad,z['point'],'tt581-emergency');W.validate_record(q,z['point'],z['point']['opening_count'])
        if not q['clearance']['clear']:raise ValueError('Extra physical reply clearance fails')
        point=z['point'];d=next(v for v in point['placements']['delivered']if v['leg']==c['leg']+1)
        hit=d['far_contact'];sep=next(v for v in point['events']if v['kind']=='separation'and v.get('collider')=='rival_racket'
            and hit['time']<=v['time']<=d['near_bounce']['time'])
        path=a.partner.flight.outgoing(*(sep[k]for k in ('ball','velocity','spin')),-1.86)
        certificate=a.partner.atlas.screen(path,timing=True)
        if certificate is None:raise ValueError('Actual new physical departure lacks the old timed finite near patch')
        proof.append(dict(role='emergency',replay=q,far_contact=hit,actual_separation=sep,
            actual_next_legal_near_bounce=d['near_bounce'],timed_near_patch=certificate))
    _write(T.ROOT/'independent-signed-proof.json',dict(protocol=_hash(T.PLAN),source_sha256=_hash(Path(__file__)),
        proofs=proof,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        near_policy_used=False,camera_used=False,forced_contacts=False))
    print('TT581 verified',r['matched'],r['protected'],'advance',r['advance'],flush=True)


if __name__=='__main__':verify()
