"""Read-only intake audit of actual TT583 flights and matched actuator trials.

No court, renderer, policy, rollout or native simulator is imported or run.
Use --require-complete for a settled final receipt audit.
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import gzip
import json
from math import ceil,dist
from pathlib import Path
from statistics import median

ROOT=Path('artifacts/tt583_neighboring_arrivals')


@lru_cache(maxsize=256)
def read(path):
    path=Path(path)
    with (gzip.open(path,'rt')if path.suffix=='.gz'else path.open())as f:return json.load(f)


def digest(x):return sha256(json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()
def filehash(p):return sha256(Path(p).read_bytes()).hexdigest()


def same(a,b):
    """Keep exactness separate from any small numerical discrepancy."""
    delta=[]
    def walk(x,y):
        if isinstance(x,dict):
            if not isinstance(y,dict)or x.keys()!=y.keys():return False
            return all(walk(x[k],y[k])for k in x)
        if isinstance(x,list):
            if not isinstance(y,list)or len(x)!=len(y):return False
            return all(walk(v,w)for v,w in zip(x,y))
        if isinstance(x,(int,float))and not isinstance(x,bool)and isinstance(y,(int,float))and not isinstance(y,bool):
            delta.append(abs(x-y));return True
        return x==y
    shape=walk(a,b)
    return dict(exact=digest(a)==digest(b),same_shape=shape,max_abs=None if not shape else max(delta,default=0.))


def delivered(q,k):return next((d for d in q['placements']['delivered']if d['leg']==k),None)


def separation(q,hit,collider):
    if hit is None:return None
    return next((e for e in q['events']if e['kind']=='separation'and e.get('collider')==collider and e['time']>=hit['time']),None)


def preceding(q,k):
    if not k:return None
    d=delivered(q,k-1);hit=None if d is None else d['near_contact']
    if not hit:return None
    sep=separation(q,hit,'learner_racket')
    award=next((e for e in q['events']if e['kind']=='legal_return'and e.get('side')==1 and e['time']>=hit['time']),None)
    return dict(contact=hit,separation=sep,award=award,paid=bool(d['near_landed']))


def incoming(q,k):
    d=delivered(q,k)
    if not d or not d['far_contact']or not d['near_bounce']:return None
    hit=d['far_contact'];bounce=d['near_bounce'];sep=separation(q,hit,'rival_racket')
    if not sep or sep['time']>bounce['time']:return None
    return dict(contact=hit,separation=sep,bounce=bounce)


def arrival_hash(packet):
    return None if packet is None else digest([packet['contact'],packet['separation'],packet['bounce']])


def overlap(a,b):return sorted(set(a)&set(b))


def run(root=ROOT):
    root=Path(root);planpath=root/'protocol.json';p=read(planpath);errors=[];pending=[];rows=[];files={str(planpath):filehash(planpath)}
    def require(ok,where,message):
        if not ok:errors.append(dict(where=where,reason=message))
    for path,h in p['pins'].items():require(filehash(path)==h,path,'sealed source hash differs')
    groups={'families':p['families'],'other_practice':p['other_practice'],'unrelated':p['unrelated']}
    identity={}
    for group,cases in groups.items():
        rr=[]
        for c in cases:
            whole=read(c['origin']);q=whole['points'][c['point']];parent=whole['points'][0]['card']['id']
            files[c['origin']]=filehash(c['origin'])
            require(q['card']['id']==c['id'],c['id'],'actual target release differs')
            require(parent==c.get('parent_id',parent),c['id'],'true source-game parent differs')
            rr.append(dict(id=c['id'],parent=parent,launch=digest({k:v for k,v in q['shot'].items()if k!='id'})))
        identity[group]=rr
        for key in ('id','parent','launch'):require(len({r[key]for r in rr})==len(rr),group,f'duplicate {key} within group')
    leakage={}
    for a,b in (('families','other_practice'),('families','unrelated'),('other_practice','unrelated')):
        leakage[a+'__'+b]={key:overlap([r[key]for r in identity[a]],[r[key]for r in identity[b]])for key in ('id','parent','launch')}
        require(not any(leakage[a+'__'+b].values()),a+'__'+b,'training/held parent, release or launch overlaps')
    receipt_count=Counter();variant_count=Counter();future_targets={}
    for i,c in enumerate(p['families']):
        original=read(c['origin'])['points'][c['point']];k=c['leg'];prior=preceding(original,k)
        center_d=delivered(original,k);oldrequest=next(v for v in original['placements']['requested']if v['leg']==k)
        centerpath=Path('artifacts/tt573_new_motor_effects/expanded')/f"acq-{c['index']:03}-00.json.gz"
        center=read(centerpath);files[str(centerpath)]=filehash(centerpath)
        typ='earned_preceding_stroke'if k else'opening_feed'
        require(len({digest(v['target'])for v in c['variants']})==4,c['id'],'neighbor requests duplicate each other')
        for v in c['variants']:
            label=v['label'];key=f'{i:02}-{label}';flight=root/f'flight-{key}.json.gz'
            markers={name:root/f'{name}-{key}.json'for name in ('unoffered','no-cue')}
            trialpaths={mode:root/f'trial-{key}-{mode:02}.json.gz'for mode in p['modes']}
            found={mode:read(f)for mode,f in trialpaths.items()if f.exists()}
            row=dict(family=i,id=c['id'],true_parent=identity['families'][i]['parent'],leg=k,kind=typ,
                variant=label,split='fit'if label.startswith('fit_')else'test',requested_target=v['target'],
                intended_dx=v['intended_dx'],requested_delta=[a-b for a,b in zip(v['target'],oldrequest['target'])],
                markers=[m for m,f in markers.items()if f.exists()],actual_trials=len(found))
            if not flight.exists():
                row['status']='pending_flight';pending.append(key);rows.append(row);continue
            data=read(flight);q=data['points'][0];files[str(flight)]=filehash(flight)
            require(data['protocol']==filehash(planpath),key,'flight protocol differs')
            require(q['card']==original['card']and q['shot']==original['shot'],key,'original card/serve changed')
            requests={z['leg']:z for z in q['placements']['requested']};r=requests.get(k)
            for leg,request in requests.items():
                if leg!=k:future_targets.setdefault((i,leg),set()).add(digest(request['target']))
            require(r is not None and r['target']==v['target'],key,'actual designated far request differs')
            row['request_time_s']=None if r is None else r['time_s']
            common=[z for z in original['placements']['requested']if z['leg']!=k and z['leg']in requests]
            require(all(z['target']==requests[z['leg']]['target']for z in common),key,'a common non-designated request changed')
            row['non_designated_request_checks']=len(common)
            if k:
                actual_prior=preceding(q,k)
                row['preceding']={name:same(prior[name],None if actual_prior is None else actual_prior[name])for name in ('contact','separation','award')}
                row['preceding_paid']=bool(actual_prior and actual_prior['paid']and actual_prior['award'])
                require(row['preceding_paid'],key,'previous actual near stroke did not earn official award')
                for name,match in row['preceding'].items():require(match['exact'],key,f'previous {name} changed')
                n=ceil(prior['separation']['time']*60.-1e-7)
                row['signed_prefix_through_separation_exact']=q['actions'][:n]==original['actions'][:n]
                require(row['signed_prefix_through_separation_exact'],key,'signed approach through separation changed')
                previous_events=lambda pt:[e for e in pt['events']if e['time']<=prior['separation']['time']]
                row['event_prefix_through_separation_exact']=previous_events(q)==previous_events(original)
                require(row['event_prefix_through_separation_exact'],key,'earlier physical event prefix changed')
                through_award=ceil(prior['award']['time']*60.-1e-7)
                row['signed_prefix_through_award_exact']=q['actions'][:through_award]==original['actions'][:through_award]
                row['request_before_previous_award']=bool(r and r['time_s']<prior['award']['time'])
            packet=incoming(q,k);row['physical_incoming']=packet is not None
            row['native_point_reason']=q['reason']
            require(not packet or packet['bounce']['side']==-1,key,'arrival lacks legal near-side award')
            if packet:
                d=delivered(q,k);require(d['target']==v['target'],key,'delivered physical request target differs')
                row['actual_bounce']=packet['bounce']['location'];row['receive_line']=d['receive_line']
                row['center_receive_line']=center_d['receive_line']
                row['actual_incoming_changed_from_center']=arrival_hash(packet)!=arrival_hash(incoming(original,k))
                row['bounce_delta']=[a-b for a,b in zip(row['actual_bounce'],center_d['near_bounce']['location'])]
                if d['receive_line']and center_d['receive_line']:
                    row['receive_position_delta_m']=dist(d['receive_line']['xyz'],center_d['receive_line']['xyz'])
                    row['receive_velocity_delta_mps']=dist(d['receive_line']['velocity'],center_d['receive_line']['velocity'])
                    row['receive_lateral_delta_m']=d['receive_line']['xyz'][0]-center_d['receive_line']['xyz'][0]
            if row['markers']:
                require(not found,key,'invalid-feed/no-cue marker coexists with action trials')
                if 'unoffered'in row['markers']:
                    marker=read(markers['unoffered'])
                    require(packet is None,key,'unoffered marker hides a real incoming')
                    require(marker['case']==c['id']and marker['reason']==q['reason']and marker['request']==r,
                            key,'unoffered marker differs from actual flight')
                if 'no-cue'in row['markers']:
                    marker=read(markers['no-cue'])
                    require(packet is not None,key,'no-cue marker lacks a physical incoming')
                    require(marker['case']==c['id']and marker['arrival']==arrival_hash(packet),key,'no-cue marker differs from actual flight')
                row['status']='unoffered'if'unoffered'in row['markers']else'no_cue'
            elif len(found)!=len(p['modes']):
                row['status']='pending_actions';pending.append(key)
            else:
                zero=found[0];row['status']='scorable'if all(b['scorable']for b in found.values())else'unscorable'
                row['full_cut_identity']=len({digest(b['cut'])for b in found.values()})==1
                require(row['full_cut_identity'],key,'candidate actions have different public/body/reference cuts')
                n=zero['cut']['t'];require(zero['cut']['prefix']==digest(q['actions'][:n]),key,'cut action-prefix certificate differs')
                require(zero['actual_suffix']==q['actions'][n:n+len(zero['actual_suffix'])],key,'zero suffix differs from actual flight')
                row['first5_command_sequences_distinct']=len({digest(b['actual_suffix'][:5])for b in found.values()})
                hashes=[];row['actions']={}
                for mode,b in found.items():
                    files[str(trialpaths[mode])]=filehash(trialpaths[mode]);receipt_count['actual_trials']+=1
                    require(b['protocol']==filehash(planpath),key,'actuator trial protocol differs')
                    actual=incoming(b,k);actual_hash=arrival_hash(actual);hashes.append(actual_hash)
                    require(actual_hash==b['target']['incoming'],key,'stored incoming hash differs from actual native events')
                    require(actual_hash==arrival_hash(packet),key,'candidate actions receive different physical balls')
                    require(b['requested']==v['target'],key,'stored trial request differs')
                    actual_requests={r['leg']:r for r in b['placements']['requested']}
                    require(k in actual_requests and actual_requests[k]['target']==v['target'],key,'native action trial request differs')
                    require(delivered(b,k)['target']==v['target'],key,'native action delivery target differs')
                    for leg,request in actual_requests.items():
                        if leg!=k:future_targets.setdefault((i,leg),set()).add(digest(request['target']))
                    require(b['placements']['card']==original['card'],key,'candidate uses another native card')
                    require(b['actual_bounce']==delivered(b,k)['near_bounce']['location'],key,'actual bounce annotation differs')
                    first=b['public_suffix'][0]
                    require(first['t']==b['cut']['t']and all(first[a]==b['cut'][a]for a in ('x','q','ref')),
                            key,'first actual public observation differs from recorded decision cue')
                    row['actions'][str(mode)]=dict(scorable=b['scorable'],outcome=b['target'],controls=len(b['actual_suffix']))
                row['incoming_identity_all_actions']=len(set(hashes))==1
                row['public_ball_cue_delta_l2']=dist(zero['cut']['x'],center['cut']['x'])
                row['encoder_cue_delta_l2_rad']=dist(zero['cut']['q'][:5],center['cut']['q'][:5])
            variant_count[(typ,row['split'],row['status'])]+=1;rows.append(row)
    for key,values in future_targets.items():require(len(values)==1,str(key),'non-designated target varies across variants/actions')
    ranges=[]
    for i,c in enumerate(p['families']):
        rr=[r for r in rows if r['family']==i];train=[r['receive_line']['xyz'][0]for r in rr if r['split']=='fit'and r.get('receive_line')]
        if delivered(read(c['origin'])['points'][c['point']],c['leg'])['receive_line']:
            train.append(delivered(read(c['origin'])['points'][c['point']],c['leg'])['receive_line']['xyz'][0])
        for r in rr:
            if r['split']=='test'and r.get('receive_line')and train:
                ranges.append(dict(id=c['id'],variant=r['variant'],actual_x=r['receive_line']['xyz'][0],
                    training_x_interval=[min(train),max(train)],inside_training_x_interval=min(train)<=r['receive_line']['xyz'][0]<=max(train)))
    position=[r['receive_position_delta_m']for r in rows if'receive_position_delta_m'in r]
    velocity=[r['receive_velocity_delta_mps']for r in rows if'receive_velocity_delta_mps'in r]
    stats=dict(expected_families=len(p['families']),earned_parent_families=sum(c['leg']>0 for c in p['families']),
        opening_feed_families=sum(c['leg']==0 for c in p['families']),expected_variant_flights=sum(len(c['variants'])for c in p['families']),
        saved_flights=sum('physical_incoming'in r for r in rows),actual_trials=receipt_count['actual_trials'],
        status=dict(Counter(r['status']for r in rows)),strata=[dict(kind=k[0],split=k[1],status=k[2],n=v)for k,v in sorted(variant_count.items())],
        preceding_contact_separation_award_checks=sum(c['leg']>0 for c in p['families'])*4,
        unchanged_own_signed_commands_through_prior_award=sum(r.get('signed_prefix_through_award_exact',False)for r in rows),
        request_already_drawn_before_prior_award=sum(r.get('request_before_previous_award',False)for r in rows),
        exact_public_cuts=sum(r.get('full_cut_identity',False)for r in rows),
        exact_incoming_action_sets=sum(r.get('incoming_identity_all_actions',False)for r in rows),
        distinct_non_designated_request_slots_checked=len(future_targets),
        actual_incoming_changed_from_center=sum(r.get('actual_incoming_changed_from_center',False)for r in rows),
        assigned_additional_fit_attempts=sum(r['split']=='fit'for r in rows),
        valid_additional_fit_contexts=sum(r['split']=='fit'and r['status']=='scorable'for r in rows),
        observed_position_delta_mm=None if not position else dict(median=1000*median(position),max=1000*max(position)),
        observed_velocity_delta_mps=None if not velocity else dict(median=median(velocity),max=max(velocity)),
        held_actual_x_inside_training_interval=sum(r['inside_training_x_interval']for r in ranges),held_actual_x_interval_evaluable=len(ranges))
    stats['held_x_by_label']={label:dict(valid=sum(r['variant']==label for r in ranges),
        inside=sum(r['variant']==label and r['inside_training_x_interval']for r in ranges))
        for label in ('test_inner','test_outer')}
    stats['requested_absolute_component_delta_median']=[median(abs(r['requested_delta'][j])for r in rows)for j in range(4)]
    out=dict(schema='tt583-independent-saved-intake-physics-audit-v1',protocol_sha256=filehash(planpath),
        verifier_sha256=filehash(Path(__file__)),complete=not pending,pass_all=not errors and not pending,
        summary=stats,identities=identity,group_overlap=leakage,rows=rows,held_realized_x_ranges=ranges,
        pending=pending,errors=errors,input_sha256=files,
        scope='Read-only saved native events, observations and actual signed controls. No native replays, '
            'new trajectories, policy fitting or outcome-based enrollment. Original9earnedparentfamilies '
            'and3openingfeedfamilies are separated. Testneighborrequests share trained parents; the8 '
            'unrelated original cuts are whole-parent held. Unoffered/no-cue/censored variants remain '
            'assigned, never converted to losses or silently replaced. Actual neighborhoods are described '
            'at the same recorded y=-1.1receive plane, separately from requested target offsets. '
            'This verifies recorded causal invariants, not independent simulator reissue or generalization.')
    dest=root/'incoming-audit.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(dest)
    print(json.dumps(dict(complete=out['complete'],pass_all=out['pass_all'],summary=stats,errors=errors,pending=pending),indent=2))
    return out


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,default=ROOT)
    a.add_argument('--require-complete',action='store_true');q=a.parse_args();result=run(q.root)
    if result['errors']or(q.require_complete and not result['complete']):raise SystemExit(1)
