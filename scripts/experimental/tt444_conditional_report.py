"""Verify identical live opportunities, then audit genuinely frozen full games."""
from collections import Counter

import numpy as np

from . import tt444_conditional_prior as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

RESULT=t.ROOT/'results.json'


def tally(rows):
    v=[]; ends=Counter(); choices=Counter(); touches=Counter(); instances=[];shards=[];cpu=0.
    for g in rows:
        own,far=(g['score'][k] for k in ('learner','opponent'))
        z=g['placements']['delivered'];d={p['leg']:p for p in z}
        assert own==sum(q['near_landed'] for q in z) and far==len(z)
        answered=sum(bool(p['near_landed'] and j+1 in d) for j,p in d.items())
        fragments={}
        for j,p in d.items():
            k=(j,t.C.mixed.h.arrival(g['events'],p))
            fragments[k]=dict(paid=bool(p['near_landed']),powered=bool(p['near_landed'] and j+1 in d),touch=bool(p['near_contact']))
        shards.append(fragments)
        touches['offered']+=far; touches['fault_touched']+=sum(not q['near_landed'] and bool(q['near_contact']) for q in z)
        touches['fault_untouched']+=sum(not q['near_landed'] and not q['near_contact'] for q in z)
        touches['no_opening']+=0 not in d
        late_count=0
        for s in g['chosen']:
            assert s['cue']<=s['reward_tick']
            if not s['credited']:choices['no_actual_feed']+=1;continue
            choices['actual']+=1
            choices['ordinary_neutral_observations']+=bool(s['decision']['neutral_training'])
            choices['unpaid_untouched']+=not s['legal'] and not s['native_touch_only_audit']
            choices['unpaid_touched']+=not s['legal'] and s['native_touch_only_audit']
            positive=(s['option']!=0 and s['peak_actual_change']>t.OBS_EPS)
            if positive:
                choices[t.b.NAMES[s['option']]]+=1
                choices['actual_changed']+=1;choices['changed_powered']+=s['powered']
                choices['changed_later']+=s['public_index']>1;late_count+=s['public_index']>1
        if g['initial_probe']:
            k=g['initial_probe']['public_index'];q=next(s for s in g['chosen'] if s['public_index']==k)
            instances.append(dict(id=g['id'],mode='earlier' if k==1 else 'later',public_index=k,
                                  credited=q['credited'],official=q['legal'],powered=q['powered'],
                                  chosen=q['option'],p_choice=q['decision']['recorded_selection_probability'],
                                  changed=q['peak_actual_change'],hash=q['native_arrival_only_audit']))
        v.append([own,far,answered]);ends[g['state']]+=1;cpu+=g['cpu_s']
    v=np.array(v)
    return dict(legal_far_power=v.sum(axis=0).tolist(),point_totals=v.tolist(),mid=float(np.median(v[:,0])),
                m5=int(sum(v[:,0]>=5)),m10=int(sum(v[:,0]>=10)),zeros=int(sum(v[:,0]==0)),maximum=int(max(v[:,0])),
                evidence=dict(touches),issued=dict(choices),pilot_receipts=instances,ends=dict(ends),cpu_s=cpu),shards


def audit_practice(w,c,plan):
    all0=0;common=[]; before=0; feed=0; changed=0; absent=[]
    for a,b,card in zip(w,c,plan['decks']['practice']['assessment'],strict=True):
        if a['id']!=b['id'] or b['id']!=card['id']:raise ValueError('Dropped or reordered a physically enrolled start')
        x,y=a['initial_probe'],b['initial_probe']
        if not card['probe']:
            if x or y or a['actions']!=b['actions']:raise ValueError('A preassigned neutral point was not pure G5')
            all0+=1;continue
        if bool(x)!=bool(y):raise ValueError('The adapting ranking affected probe availability')
        if x is None:
            absent.append(card['id'])
            if a['actions']!=b['actions']:raise ValueError('A no-probe point changed the actual actor')
            continue
        k=x['public_index']
        equal=all(x[v]==y[v] for v in ('clock','public_index','physical_prefix','camera','encoders','reference','key'))
        if not equal:raise ValueError('The two explorers did not have the same actual opportunity')
        members=[next(z for z in f['chosen'] if z['public_index']==k) for f in (a,b)]
        q,v=members
        if q['credited']!=v['credited'] or q['native_arrival_only_audit']!=v['native_arrival_only_audit']:
            raise ValueError('The acquired actual incoming ball is not the same between arms')
        feed+=q['credited'];changed+=q['peak_actual_change']>t.OBS_EPS and v['peak_actual_change']>t.OBS_EPS
        same=x['option']==y['option']
        if same:
            if digest_json(a['actions'])!=digest_json(b['actions']) or digest_json(a['events'])!=digest_json(b['events']):
                raise ValueError('Identical sign on an identical physical point unexpectedly diverged')
        common.append(dict(id=card['id'],leg=k-1,same_physical_receive=q['credited'],different_options=not same,
                           actual_changed=[z['peak_actual_change']>t.OBS_EPS for z in members],
                           paid=[z['legal'] for z in members],powered=[z['powered'] for z in members],
                           actions=[t.b.NAMES[z['option']] for z in members],
                           selected_probability=[z['decision']['recorded_selection_probability'] for z in members]))
    return dict(total=len(w),neutral=all0,shared_probe_cues=len(common),no_supported_probe=absent,
                actual_balls=feed,equally_actuated=changed,
                different_action_pairs=sum(z['different_options'] for z in common),whole_probe_records=common)


def run():
    p=t.seal();all={}
    for s,roles in t.ROLES.items():
        r={}; k={}; games={}
        for role in roles:
            d=_read(t.path(s,role));v=d['rows']
            if d['protocol']!=_hash(t.PLAN) or [x['id'] for x in v]!=[a['id'] for a in p['decks'][s]['assessment']]:
                raise ValueError('Missing or changed physical point')
            r[role],k[role]=tally(v);games[role]=v
            r[role]['tape']=_hash(t.path(s,role))
        stage=dict(roles=r)
        if s=='practice':
            stage['common_probe']=audit_practice(games['warm'],games['cold'],p)
        else:
            out={}
            for role in ('warm','cold'):
                if any(x['initial_probe'] or any(z['decision'].get('in_live_probe') for z in x['chosen']) for x in games[role]):
                    raise ValueError('A frozen held actor explored or learned')
                changes=[]; exact=0
                for ca,m,n in zip(p['decks'][s]['assessment'],k['frozen'],k[role],strict=True):
                    for j in sorted(m.keys()&n.keys()):
                        exact+=j[0]==0
                        if m[j]!=n[j]:changes.append(dict(id=ca['id'],leg=j[0],arrival=j[1],old=m[j],new=n[j]))
                delta=(np.asarray(r[role]['point_totals'])-np.asarray(r['frozen']['point_totals']))[:,0]
                out[role]=dict(exact_openings=exact,changes=changes,mean_points=float(delta.mean()),
                               longer=int(sum(delta>0)),shorter=int(sum(delta<0)),same=int(sum(delta==0)))
            stage['exact_matches']=out
        all[s]=stage
        print('TT444',s,{k:(v['legal_far_power'],v['mid'],v['zeros'],v['m5'],v['issued'].get('actual_changed',0))
                         for k,v in r.items()},flush=True)
        if s=='practice':
            print('TT444 matched',stage['common_probe'],flush=True)
        else:print('TT444 exact',stage['exact_matches'],flush=True)
    _write(RESULT,dict(protocol=_hash(t.PLAN),stages=all))
    for role in ('warm','cold'):
        book=t.recall(role,'held')
        _write(t.ROOT/f'endpoint-{role}.json.gz',dict(protocol=_hash(t.PLAN),practice=_hash(t.path('practice',role)),
              unselected_neutral_bank=_hash(t.BANK),ordinary_live=book.live,actually_selected_live=book.probes))
    return all


if __name__=='__main__':run()
