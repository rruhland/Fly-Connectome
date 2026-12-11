"""Read-only full-play scoring and causal per-shot episodic provenance."""
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

import numpy as np

from . import tt585_whole_course as C,tt573_whole_games as stats,tt583_incoming_audit as physical
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


def current_window(point,leg):
    d=physical.delivered(point,leg)
    if not d or not d['far_contact']:return None
    stop=(d['near_contact']or point['terminal'])['time']
    found=[w for w in point['windows']if d['far_contact']['time']<=w['t']/60.<=stop]
    return found[0]if len(found)==1 else None


def paired(a,b,left,right,identity):
    result=[]
    for pi,(x,y)in enumerate(zip(a['points'],b['points'])):
        if x['card']!=y['card']or x['shot']!=y['shot']:continue
        ox,oy=rally_outcomes(x['events']),rally_outcomes(y['events'])
        for leg,(u,v)in enumerate(zip(ox,oy)):
            if u['reward']is None or v['reward']is None:continue
            dx,dy=physical.incoming(x,leg),physical.incoming(y,leg)
            if dx is None or dy is None or physical.arrival_hash(dx)!=physical.arrival_hash(dy):continue
            wx,wy=current_window(x,leg),current_window(y,leg)
            if not wx or not wy:continue
            samecut=wx['public_cut']==wy['public_cut'];tick=min(wx['t'],wy['t'])
            sameprefix=x['actions'][:tick]==y['actions'][:tick]
            if not samecut or not sameprefix:continue
            result.append(dict(id=identity,point=pi,leg=leg,clock=tick,left=left,right=right,
                left_legal=u['legal'],right_legal=v['legal'],left_powered=u['powered'],right_powered=v['powered'],
                left_mode=int(wx['mode']),right_mode=int(wy['mode']),exact_cut=True,exact_prior_actions=True,
                incoming=physical.arrival_hash(dx),right_memory=wy['episodic']))
    return result


def baseline_reference(records):
    rows=[]
    for stage,index,z in records:
        for pi,pt in enumerate(z['points']):
            feedback={r['t']:r for r in pt['public_reward_feedback']}
            for w in pt['windows']:
                f=feedback.get(w['t'])
                if not f:continue
                memory=w['episodic'];why=memory['evidence'];dummy=memory['zero_reference_dummy']
                nominal=np.asarray(w['real_baseline_u']);fake=np.asarray(dummy['nominal_u'])
                actual_choice=0 if why['keep_baseline']else why['proposed']
                rows.append(dict(stage=stage,index=index,id=pt['card']['id'],point=pi,t=w['t'],actual_own_reward=f['legal'],
                    true_reference_twin_error=w['true_reference_twin_error'],
                    true_reference_l2=float(np.linalg.norm(np.asarray(w['real_reference'])[:5])),
                    dummy_command_difference_max=float(np.max(abs(nominal-fake))),
                    real_memory_choice=actual_choice,dummy_memory_choice=dummy['choice'],
                    real_memory=why,dummy_memory=dummy['evidence']))
    paid=[r for r in rows if r['actual_own_reward']==1.]
    return dict(rows=rows,queries=len(rows),actually_paid_queries=len(paid),
        all_actual_reference_twins_exact=all(r['true_reference_twin_error']==0. for r in rows),
        paid_reference_nonzero=sum(r['true_reference_l2']>0. for r in paid),
        paid_dummy_command_differs=sum(r['dummy_command_difference_max']>1e-12 for r in paid),
        paid_dummy_memory_decision_differs=sum(r['real_memory_choice']!=r['dummy_memory_choice']for r in paid),
        paid_real_memory_would_keep_baseline=sum(r['real_memory_choice']==0 for r in paid),
        interpretation='All actual commands use the true servo reference. Zero-reference clones are unissued '
            'same-precommand-history diagnostics. Paid query labels are settled solely by ordinary own '
            'award times and actual natural fault. A dummy choice is never scored as physical play.')


def measures(records):
    return stats.stats([dict(z,native_censored=z.get('censored',False))for z in records])


def main():
    p=C.check();detail={};summary={};pairs={};records=[];complete=True
    for stage,n in (('fresh',24),('old',12)):
        detail[stage]=[];bank={role:[]for role in C.ROLES};pairs[stage]=[]
        for i in range(n):
            d,k,identity=C.context(p,stage,i);row=dict(index=i,id=identity,width=d['assessment'][k]['exposure'],roles={});loaded={}
            for role in C.ROLES:
                f=C.path(stage,i,role)
                if stage=='old'and role=='repair'and not f.exists():f=C.M.old.whole.path('old',i,'center')
                if not f.exists():complete=False;continue
                z=_read(f);bank[role].append(z);loaded[role]=z
                row['roles'][role]=dict(score=z['returns'],complete=z['complete'],censored=z.get('censored',False),source=str(f),sha256=_hash(f))
                if not z['complete']:complete=False
                if role=='base'and z['complete']:records.append((stage,i,z))
                if z['complete']:C.A.S.match.verify_stream(z,d,k)
            if all(role in loaded for role in C.ROLES):
                for role in ('base','repair'):
                    pairs[stage].extend(paired(loaded[role],loaded['episodic'],role,'episodic',identity))
            detail[stage].append(row)
        summary[stage]={role:dict(all=measures(bank[role]),width={w:measures([z for z in bank[role]if z['points'][0]['card']['exposure']==w])
            for w in C.A.WIDTHS})for role in C.ROLES}
    matched=[r for group in pairs.values()for r in group]
    new=[r for r in matched if r['left']=='base'and not r['left_legal']and r['right_legal']]
    kept=[r for r in matched if r['left']=='repair'and not r['left_legal']and r['right_legal']and r['right_mode']==0]
    lost=[r for r in matched if r['left']=='base'and r['left_legal']and not r['right_legal']]
    pairscore={}
    for stage in detail:
        pairscore[stage]={}
        for role in ('base','repair'):
            valid=[r for r in detail[stage]if role in r['roles']and'episodic'in r['roles']and
                r['roles'][role]['complete']and r['roles']['episodic']['complete']]
            ds=[r['roles']['episodic']['score']-r['roles'][role]['score']for r in valid]
            pairscore[stage][role]=dict(n=len(ds),wins=sum(v>0 for v in ds),losses=sum(v<0 for v in ds),ties=ds.count(0),deltas=ds)
    z=dict(protocol=_hash(C.PLAN),memory=_hash(C.M.MODEL),complete=complete,summary=summary,rows=detail,paired_scores=pairscore,
        exact_matched_current=pairs,genuine_paired_repairs=new,baseline_payments_retained_against_repair=kept,
        genuine_paired_paid_losses=lost,reference_diagnostic=baseline_reference(records))
    z['exact_complete_baseline_paths']={}
    for stage,rows in detail.items():
        exact=[]
        for r in rows:
            if not all(k in r['roles']for k in ('base','episodic')):continue
            a,b=(_read(Path(r['roles'][k]['source']))for k in ('base','episodic'))
            if all(digest_json([q[k]for q in a['points']])==digest_json([q[k]for q in b['points']])
                   for k in ('actions','events','placements','counted_times','terminal')):exact.append(r['index'])
        z['exact_complete_baseline_paths'][stage]=dict(n=len(exact),indices=exact)
    physical_records=[_read(f)for f in C.OUT.glob('*.json.gz')]
    z['new_physical_acquisition']=dict(streams=len(physical_records),
        points=sum(len(r['points'])for r in physical_records),
        controls=sum(len(q['actions'])for r in physical_records for q in r['points']),
        clock=_read(C.ROOT/'whole-clock.json'),
        historical_repair='Eleven old repair streams reused after one full current parity sentinel; not charged as new physics.')
    z['measured_stages']={name:_read(C.ROOT/f)for name,f in (
        ('memory_extraction','memory.json'),('memory_audit','memory-audit.json'),
        ('whole_native','whole-clock.json'),('decision_audit','decision-audit.json'),
        ('signed_physics','independent-signed-witness.json'))if(C.ROOT/f).exists()}
    # Preserve only stage cost here; full evidence remains in its hashed file.
    z['measured_stages']={k:{q:v[q]for q in ('cpu_s','wall_s')if q in v}for k,v in z['measured_stages'].items()}
    z['conclusion']='Two actual same-incoming repairs and substantially improved retention versus repair-only, '
    z['conclusion']+='but no broad upgrade: fresh total99<baseline111 and old total112<161. Frozen endpoint, no post-exam tuning.'
    normalize=C.A.S.C.servo.util.normalize;_write(C.ROOT/'whole-results.json',normalize(z))
    print('TT585 REPORT',complete,{s:{role:v['all']for role,v in q.items()}for s,q in summary.items()},
          'matched repairs/retained/lost',len(new),len(kept),len(lost),flush=True)


if __name__=='__main__':main()
