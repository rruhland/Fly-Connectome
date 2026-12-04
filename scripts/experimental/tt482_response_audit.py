"""Separate causal opening changes, real full-point counts and TT482 body authority."""
from collections import Counter

import numpy as np

from . import tt482_response_course as c, tt482_response_search as s
from .tt4_transfer_trial import _hash,_read,_write
from .tt475_effect_report import actual_departure,summarize_scores
from .tt_rally_credit import rally_outcomes


def actual_compare(a,b):
    P=a['placements']['delivered'];Q=b['placements']['delivered'];A=rally_outcomes(a['events']);B=rally_outcomes(b['events'])
    s.verify_candidate(dict(game=a),dict(game=b))
    if len(P)!=len(A) or len(Q)!=len(B) or sum(q['legal'] for q in A)!=a['own'] or sum(q['legal'] for q in B)!=b['own']:
        raise ValueError('Complete physical score no longer agrees with native matched launch')
    if P:
        before=min(P[0]['far_contact']['step'],Q[0]['far_contact']['step']);
        if a['actions'][:before]!=b['actions'][:before]:raise ValueError('Archive changed controls even before incoming far strike')
    v=dict(opening=[q[0]['legal'] if q else None for q in (A,B)],power=[q[0]['powered'] if q else None for q in (A,B)],
           own=[a['own'],b['own']],net=b['own']-a['own'],acted=len(b['impulse']),
           command_magnitude=max((max(map(abs,r['delta'])) for r in b['impulse']),default=0.),
           native_fault=[int(sum(not p['legal'] for p in q)) for q in (A,B)],winning=[sum(r['won_on_return'] for r in q) for q in (A,B)])
    for k,d in (('base',a),('trial',b)):
        if not any(r['kind']=='point' for r in d['events']):raise ValueError('Simulated rally stopped short of a native point')
        v['held_floor_'+k]=next(x.get('reason') for x in reversed(d['events']) if x['kind']=='point')
    return v


def run():
    p=c.seal();archive=_read(c.BASE);r={row['key']:row for row in archive['rows']};B={};e=[]
    for card in p['extra_lotteries']:
        i=card['id'];k=f'practice/{i}';z=f'reissued/{i}';a=r[k]['game'];b=r[z]['game'];q=actual_compare(a,b)
        da=a['placements']['requested'];db=b['placements']['requested']; q['later_requests_changed']=sum(x['target']!=y['target'] for x,y in zip(da[1:],db[1:]));q['id']=i;e.append(q)
    for stage in ('practice','valid'):
        arr=[dict(row=v['game'],cpu_s=v['cpu_s']) for k,v in r.items() if k.startswith(stage+'/')]
        B[stage]=summarize_scores(arr)
    records=[];all_counts=Counter();seen=set();failed=set();Vcpu=0.
    for i in range(len(s.STEPS)):
        f=c.ROOT/f'generation-{i+1}-native.json.gz';g=c.ROOT/f'generation-{i+1}.json';v=c.ROOT/f'generation-{i+1}-validation.json.gz'
        if not g.exists():continue
        info=_read(g);native=_read(f);out=[];ct=Counter();carry={int(j['key'].split('/')[1]):j['game'] for j in native['rows'] if j['key'].startswith('0/')}
        for z in native['rows']:
            idx,j=map(int,z['key'].split('/'));q=info['nominal_plan'][j]; ident=q['id'];key=f"{'reissued' if q['future'] is not None else 'practice'}/{ident}"
            b=r[key]['game'];k=actual_compare(b,z['game']); current=carry.get(j,b)
            active_change=actual_compare(current,z['game']); x,y=k['opening']; p0,p1=active_change['opening']
            ct.update(dict(trial=1,activation=bool(k['acted']),material=k['command_magnitude']>.10,
                           signed_alternative=idx!=0,carried_baseline=idx==0,
                           protected_opening=x and y==x if x is not None else 0,rescue=x is False and y is True,spoiled=x is True and y is False,
                           rescued_from_carry=idx!=0 and p0 is False and p1 is True,spoiled_from_carry=idx!=0 and p0 is True and p1 is False,
                           blank=x is None,whole_point_better=k['net']>0,whole_point_worse=k['net']<0))
            if x is False and y is True:seen.add(ident)
            if x is True and y is False:failed.add(ident)
            if x is False:
                k['failed_opening_native_diagnostic_only']=[actual_departure(a,0) for a in (b,z['game'])]
            out.append(dict(candidate=idx,key=key,id=ident,carried_opening=active_change['opening'],carried_total=active_change['own'],**k))
        all_counts.update(ct);s0=sum(row['cpu_s'] for row in native['rows']);
        if v.exists():Vcpu+=sum(x['cpu_s'] for x in _read(v)['rows'])
        records.append(dict(generation=i+1,native_sha256=_hash(f),stats=dict(ct),rows=out,cpu_s=s0))
    final=dict(protocol=_hash(c.PLAN),base=_hash(c.BASE),motor=_hash(c.SUB),per_iteration=records,experiences=dict(all_counts),controls=B,
               later_lotteries=e,rescue_ids=sorted(seen),paid_losses=sorted(failed),physical_cpu_s=sum(q['cpu_s'] for q in records),
               validation_cpu_s=Vcpu,has_final=s.MODEL.exists())
    f=c.ROOT/'training-audit.json';_write(f,final)
    print('TT482 actual training audit',all_counts,'rescues',sorted(seen),'paid losses', sorted(failed),'CPU',final['physical_cpu_s'],Vcpu,flush=True);return final


def transfer():
    if not s.HELD.exists() or not _read(s.REPORT)['advance']:return None
    source=_read(s.HELD);p=c.seal();a={r['id']:r for r in source['rows'] if r['role']=='base'};
    b={r['id']:r for r in source['rows'] if r['role']=='trained'};table={};paired_rows=[]
    for q in p['rounds']['held']['assessment']:
        x,y=[z[q['id']] for z in (a,b)];u=actual_compare(x['points'][0]['game'],y['points'][0]['game']);
        paired_rows.append(dict(id=q['id'],scope=q['exposure'],streak=[x['value'],y['value']],**u))
    for name,d in (('base',a),('trained',b)):
        table[name]={}
        for scope in ('compact','lateral'):
            A=[v for v in d.values() if v['points'][0]['card']['exposure']==scope];v=[r['value'] for r in A]
            D=[z for r in A for p in r['points'] for z in p['game']['placements']['delivered']];
            X=[a['receive_line']['xyz'] for a in D if a['receive_line'] is not None]; X=np.asarray(X)
            table[name][scope]=dict(assigned=len(A),starts_playable=sum(bool(p['points'][0]['game']['far']) for p in A),
                scores=v,median=float(np.median(v)),zeros=v.count(0),total=sum(v),actual_deliveries=len(D),line_observed=len(X),
                receiving_x_m=[float(X[:,0].min()),float(X[:,0].max())] if len(X) else None,
                receiving_z_m=[float(X[:,2].min()),float(X[:,2].max())] if len(X) else None)
    result=dict(tape=_hash(s.HELD),model=_hash(s.MODEL),qualified_opponent_provenance=_hash(c.ROOT.parent/'tt478_short_footwork/qualification-results.json'),
                full_streak_by_initial_profile=table,matched_original_openings=paired_rows)
    _write(c.ROOT/'fresh-audit.json',result);return result


if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__);p.add_argument('--held',action='store_true');a=p.parse_args();
    if a.held:transfer()
    else:run()
