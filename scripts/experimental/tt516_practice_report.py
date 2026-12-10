"""Independent counts from the saved matched contrasts and actual stock streams."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np
from . import tt516_tilt_trials as T,tt516_tilt_learning as L
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

OUTPUT=T.ROOT/'physical-report.json'

def groups(P):
    A=[]
    for source in ('all','commission','practice','independent_hold','family_hold','natural','family'):
        G=[p for p in P if source=='all' or source=='commission' and p['commission'] or source==p['role']
           or source==('family' if p['key'].startswith('family/') else 'natural')]
        out={}
        for d in (*T.DOSE[1:],T.NEG):
            R=[(a,b) for a in G for b in a.get('comparisons',[]) if b['amount']==d]
            S=[(a,b) for a,b in R if b['same_incoming'] and b['stock'] is not None and b['alt'] is not None]
            values=Counter();scope=Counter();grades=Counter();ids=[];dep=[];geo=[]
            for a,b in S:
                key=f'{int(b["stock"])}→{int(b["alt"])}';values[key]+=1;scope[f'{a["scope"]}:{key}']+=1;grades[f'{a["kind"]}:{key}']+=1
                if key in ('0→1','1→0'):
                    ids.append(dict(parent=a['id'],key=a['key'],leg=a['leg'],label=a['kind'],change=key,
                                    powered=b['alt_power'],another_pay=b['alt_next'],stock_powered=b['stock_power'],
                                    stock_another=b['stock_next']))
                if b['public_departure_delta'] is not None:dep.append(b['public_departure_delta'])
                if 'achieved_contact_transverse_m' in b:geo.append(b['achieved_contact_transverse_m'])
            out[str(d)]=dict(offered=len(R),strict_settled=len(S),different_physical_input=sum(not b['same_incoming'] for a,b in R),
                actual_command_effects=sum(b['command_delta']>=.025 for _,b in S),parents=len({a['id'] for a,b in S}),
                receipts=dict(values),per_width=dict(scope),per_original_terminal_class=dict(grades),flips=ids,
                gain_powered=sum(not b['stock'] and b['alt_power'] for a,b in S),
                gain_next_own=sum(not b['stock'] and b['alt_next'] for a,b in S),
                before_paid=sum(bool(b['stock']) for a,b in S),after_paid=sum(bool(b['alt']) for a,b in S),
                before_powered=sum(b['stock_power'] for a,b in S),after_powered=sum(b['alt_power'] for a,b in S),
                before_second_pay=sum(b['stock_next'] for a,b in S),after_second_pay=sum(b['alt_next'] for a,b in S),
                public_outgoing_change_rows=len(dep),median_measured_delta=None if not dep else np.median(dep,axis=0).tolist(),
                same_time_contact_transverse_rows=len(geo),contact_shift_over_15mm=sum(x>.015 for x in geo))
        A.append(dict(which=source,assigned=len(G),reasons=dict(Counter(p.get('missing','sampled') for p in G)),contrasts=out))
    return A


def natural_mix(rows, counts):
    total=sum(counts.values());out={}
    for amount in T.DOSE[1:]:
        effects={}
        for kind,n in counts.items():
            x=[b['alt']-b['stock'] for a in rows if a['key'].startswith('stock/') and a['kind']==kind
               for b in a.get('comparisons',[]) if b['amount']==amount and b['same_incoming']
               and b['stock'] is not None and b['alt'] is not None]
            denominator=len(x)
            effects[kind]=dict(n=denominator,observed_stock_fraction=n/total,
                matched_mean=None if not x else sum(x)/denominator)
        # Set the contribution of classes with no intervention evidence to zero for
        # this descriptive standardization. It is NOT a deployed-policy estimate.
        observed_net=sum(z['observed_stock_fraction']*z['matched_mean'] for z in effects.values()
                         if z['matched_mean'] is not None)
        out[str(amount)]=dict(natural_mix_standardized_naive=observed_net,by_class=effects)
    return out

def audit():
    p=T.seal();g=_read(T.GRADE);corpus=_read(T.C.CORPUS);S={w['key']:w for w in corpus['rows']};times=Counter();sources=Counter()
    seen=set();unreached=[];family=[]
    for a in g['rows']:
        f=T.get_case(a);w=_read(f);original=S[a['key']]
        if w['summary']!=a or w['stock_hash']!=original['physical_hash']:raise ValueError('Summary/source mismatch')
        if a['key'].startswith('family/'):
            j=a['leg'];de=original['placements']['delivered']
            an=T.origin.arrival(original['events'],de[j]) if a['has_offer'] and de[j]['near_bounce'] else None
            family.append(dict(key=a['key'],parent=a['id'],requested=original.get('effective_target_recorded',False),incoming=an))
        if 'branches' not in w:
            rr=original['receipt'];reason='no_causal_cue' if a['has_offer'] else 'no_feed_in_point' if not rr else (
                   'own_prior_fault' if rr[-1]['paid'] is False else 'opponent_unanswered')
            unreached.append(dict(key=a['key'],leg=a['leg'],reason=reason));continue
        before=a['leg'];t=w['cut']['t'];seen.add(a['id']);z=next(b for b in w['branches'] if b['amount']==0.)
        if original['actions'][:t]!=w['prefix_actions']:raise ValueError('Nonidentical source prefix')
        if original['actions'][t:t+len(z['public'])]!=[r['u'] for r in z['public']]:raise ValueError('Recorded zero action drift')
        for b in w['branches']:
            if not all(b['public'][0][k]==z['public'][0][k] for k in ('x','q','ref','t')):raise ValueError('Public cut differs')
            rr=rally_outcomes(b['events'])
            if b['target']!=(rr[before] if len(rr)>before else None):raise ValueError('Target credit differs from actual official events')
            if b['next_own']!=(rr[before+1] if len(rr)>before+1 else None):raise ValueError('Later credit differs from actual official events')
            times['native_branch_cpu_s']+=b['cpu_s'];times['native_branch_wall_s']+=b['wall_s']
            times['native_branch_controls']+=len(b['public']);times['branches']+=1
            times['unresolved_target']+=int(not b['target'] or b['target']['reward'] is None)
        times['native_prefix_cpu_s']+=a['setup_cpu_s'];times['exact_zero_reissues']+=1
    for w in corpus['rows']:
        sources[w['source']]+=1
        times['stock_capture_cpu_s']+=w['cpu']
        times['stock_capture_wall_s']+=w['wall']
        times['stock_capture_controls']+=len(w['actions'])
        times['stock_no_feed']+=w['no_feed']
        times['certified_tt512_reuse']+=w.get('reused_tt512',False)
    R=dict(protocol_sha256=_hash(T.RULE),contrasts_sha256=_hash(T.GRADE),original_corpus_sha256=_hash(T.C.CORPUS),
           sampled_physical_parent_count=len(seen),sources=dict(sources),time=dict(times),findings=groups(g['rows']),
           missing_targets=unreached,family_requests=family,family_distinct_incoming=len({r['incoming'] for r in family if r['incoming']}),
           held_unopened=_read(T.C.plan.PLAN)['assessment'],selector=None if not L.ROWS.exists() else _read(L.ROWS),
           natural_mix_diagnostic=natural_mix(g['rows'],_read(T.C.PRIOR)['actual']),
           action_effect_not_pure_face='TT511 keeps *additional target* displacement small, not the full adaptively changed real blade path.')
    _write(OUTPUT,R);return R

if __name__=='__main__':
    ArgumentParser(description=__doc__).parse_args();audit()
