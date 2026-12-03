"""Score complete graded-width matches, preserve all playable openings and far wins."""
from collections import Counter

import numpy as np

from . import tt455_memory_integration as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

REPORT=t.ROOT/'results.json'


def summary(rows):
    visits=Counter();score=[]; keys=[]; controls=[];ended=Counter();lines=[]
    for r in rows:
        actual={z['public_index']-1:z for z in rally_outcomes(r['events'])}
        if list(actual.values())!=r['public_outcomes']:raise ValueError('Wrong public score trace')
        m={o['leg']:o for o in r['placements']['delivered']}
        if m.keys()!=actual.keys():raise ValueError('Missing genuine legal far delivery')
        ended[r['terminal']]+=1
        visits['open_delivered']+=0 in actual
        visits['open_absent']+=0 not in actual
        visits['open_paid']+=bool(0 in actual and actual[0]['legal'])
        visits['open_unreturned']+=bool(0 in actual and not actual[0]['legal'])
        visits['open_powered']+=bool(0 in actual and actual[0]['powered'])
        visits['open_won_vs_far']+=bool(0 in actual and actual[0]['won_on_return'])
        visits['ordinary_paid_all']+=sum(j['legal'] for j in actual.values())
        visits['powered_all']+=sum(j['powered'] for j in actual.values())
        visits['opponent_fail_wins_all']+=sum(j['won_on_return'] for j in actual.values())
        visits['untouched_faults']+=sum(not p['near_landed'] and p['near_contact'] is None for p in m.values())
        visits['touched_faults']+=sum(not p['near_landed'] and p['near_contact'] is not None for p in m.values())
        for j,z in m.items():
            if z['receive_line']:
                lines.append(dict(leg=j,release=r['id'],world_x=z['receive_line']['xyz'][0],legal=actual[j]['legal']))
        k={(j,t.C.mixed.h.arrival(r['events'],o)):dict(paid=bool(actual[j]['legal']),
               powered=bool(actual[j]['powered']),won_on_return=bool(actual[j]['won_on_return']),
               touched=bool(o['near_contact'])) for j,o in m.items()}
        keys.append(k)
        notes={}
        for z in r['evidence']:
            if not z['credited']:
                if z['legal_reward'] is not None:raise ValueError('A no-feed was charged as a motor fault')
                visits['unsupported_no_incoming']+=1
                continue
            if z['reward_tick']<z['cue']:raise ValueError('A future shot was credited')
            j=z['public_index']-1
            q=z['decision'];auth=z['peak_actual_change']>t.MOTION
            case=dict(mode=t.b.NAMES[z['option']],eligible=q['muscle_key'] is not None,issued=auth,guard=q.get('guard'),
                      paid=z['legal'],won_on_return=z['won_on_return'],powered=z['powered'])
            notes[(j,z['native_input_audit'])]=case
            visits['proposed']+=case['eligible']
            visits['applied']+=auth
            visits['applied_later']+=auth and j>0
            visits['applied_paid']+=auth and z['legal']
            visits['actual_held_prior_rejections']+=q.get('guard') is not None and not q.get('guard',{}).get('approved',False)
            visits['prior_legal_protected']+=q.get('guard',{}).get('old_action_legal_guard',False) and not auth and z['legal']
        controls.append(notes)
        score.append([r['score']['learner'],r['score']['opponent'],sum(z['powered'] for z in actual.values())])
    a=np.asarray(score)
    m=np.median(a[:,0])
    return dict(summary=dict(points=len(rows),legal_far_powered=a.sum(axis=0).tolist(),median=float(m),
                     zero=int(sum(a[:,0]==0)),five=int(sum(a[:,0]>=5)),ten=int(sum(a[:,0]>=10)),maximum=int(max(a[:,0])),
                     counts=dict(visits),stop=dict(ended),scores=score,actual_receive_lines=lines,
                     cpu_s=sum(q['cpu_s'] for q in rows)),keys=keys,decision=controls)


def comparison(g,h,ids):
    exact=0;n=0;changes=[];new=[];lost=[];kept=0
    score=np.asarray(h['summary']['scores'])[:,0]-np.asarray(g['summary']['scores'])[:,0]
    for i,left,right,c in zip(ids,g['keys'],h['keys'],h['decision'],strict=True):
        for key in sorted(left.keys()&right.keys()):
            exact+=key[0]==0;n+=1;old,now=left[key],right[key]
            if old['paid'] and now['paid']:kept+=1
            if old!=now:
                a=dict(id=i,leg=key[0],fingerprint=key[1],base=old,other=now,control=c.get(key))
                changes.append(a)
                if old['paid'] and not now['paid']:lost.append(a)
                if not old['paid'] and now['paid']:new.append(a)
    rng=np.random.default_rng(t.SEED); boot=np.mean(rng.choice(score,(10000,len(score))),axis=1)
    return dict(legally_kept=kept,exact_arrivals=n,exact_openings=exact,new_legal=new,lost_legal=lost,
                exact_changes=changes,longer=int(sum(score>0)),shorter=int(sum(score<0)),same=int(sum(score==0)),
                mean=float(score.mean()),boot95=np.quantile(boot,[.025,.975]).tolist())


def report():
    p=t.seal();bank=t.fit();data={}
    for s,roles in t.ROLES.items():
        rolesummary={};r={};ids=[c['id'] for c in p['decks'][s]['assessment']]
        for role in roles:
            f=t.path(s,role);o=_read(f);rows=o['rows']
            if o['protocol']!=_hash(t.PLAN) or [v['id'] for v in rows]!=ids:
                raise ValueError('Missing or changed held policy game')
            v=summary(rows)
            groups={k:summary([q for q in rows if q['width_band']==k])['summary'] for k in t.WIDTH}
            rolesummary[role]=dict(tape=_hash(f),all=v['summary'],by_assigned_width=groups)
            r[role]=v
        c={k:comparison(r['incumbent'],r[k],ids) for k in roles if k!='incumbent'}
        data[s]=dict(roles=rolesummary,causal_exact_comparisons=c)
        print('TT455',s,{q:(z['all']['legal_far_powered'],z['all']['median'],z['all']['zero'],
                           [z['all']['counts'][f'open_{k}'] for k in ('delivered','paid','unreturned','absent')],
                           z['all']['counts'].get('opponent_fail_wins_all'),z['all']['counts'].get('applied',0))
                          for q,z in rolesummary.items()},flush=True)
        print('TT455 matched gains/losses',{k:([x['id'] for x in v['new_legal']],[x['id'] for x in v['lost_legal']])
                                           for k,v in c.items()},flush=True)
    _write(REPORT,dict(protocol=_hash(t.PLAN),retention_bank=_hash(t.BANK),
         physical_acquisition=dict(real_pairs=len(bank['paired']),actual_gains=bank['gains'],actual_losses=bank['losses'],
                                   ordinary_including_faults=len(bank['ordinary'])),panels=data))
    return data


if __name__=='__main__':report()
