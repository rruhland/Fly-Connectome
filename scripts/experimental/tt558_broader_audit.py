"""Describe actual mechanism, activation and depth without reopening training."""
from collections import Counter,defaultdict
from statistics import median
from pathlib import Path

from . import tt558_broader_direct as A
from .tt4_transfer_trial import _hash,_read,_write

G,C,R=A.G,A.C,A.R
OUT=G.ROOT/'summary.json'


def run():
    A.seal()
    frame=_read(G.FRAME);collection=_read(C.RESULT)
    if not collection['complete']:raise ValueError('Absent enrolled native acquisition rows')
    population={}
    for role,test in [('all_later',lambda r:r['leg']>0),('acquirable',lambda r:r['visible_later_limit'])]:
        values=[z for z in frame['rows'] if test(z)]
        population[role]=dict(Counter(f"{r['width']}:{r['depth']}:{'paid' if r['paid'] else 'fault'}"
                                     for r in values))
    suppressed=Counter(r['zero_inclusion_reason'] for r in frame['rows'] if r['zero_inclusion_reason'])
    practice=Counter();splits=defaultdict(Counter);geom=defaultdict(list);camera=Counter();skips=Counter();witnesses=[]
    paid_probability=[];cpu={}
    for row in collection['rows']:
        c=row['case'];s=row['stock'];H=row['options']['half'];vals=[q['delta'] for q in row['options'].values()]
        base=G.point(c['source']);leg=c['leg'];received=base['placements']['delivered'][leg]
        A0=C.read_branch(c,'half');cut=A0['cut']
        clips=splits[f"{c['width']}/{c['depth']}"]
        clips.update(enrolled=1,cuts=cut is not None,paid=s['legal'],eligible_alternatives=sum(v is not None for v in vals))
        practice.update(enrolled=1,full=row['full_run'],half=1,original_paid=s['legal'],
                        usable_half=H['usable'],missing_cut=cut is None)
        skips[row['escalation']]+=1
        if cut:
            xyz=received['near_bounce'];hit=received['near_contact']
            ms_after=1.e3*(cut['t']/60.-xyz['time'])
            geom[c['depth']].append([ms_after,None if hit is None else 1.e3*(hit['time']-cut['t']/60.),
                                     None if hit is None else 1.e3*(hit['time']-xyz['time'])])
        legal_save=not s['legal'] and any(v==1 for v in vals)
        can_continue=any(v==1 and x['actual']['powered'] for v,x in
                        ((q['delta'],q)for q in row['options'].values()))
        preferred=any(v is not None and v>0 for v in vals)
        harmed=H['delta'] is not None and H['delta']<0.
        if legal_save:
            witnesses.append(dict(id=c['id'],leg=leg,lane=c['width'],depth=c['depth'],
                                  old_touch=c['touched'],powered=can_continue))
        clips.update(new_legal=legal_save,new_powered=can_continue,prefer_help=preferred)
        practice.update(best_new_legal=legal_save,best_new_powered=can_continue,
                        prefer_help=preferred,half_harms=harmed,
                        stock_paid_half_new_fault=bool(s['legal'] and H['actual'] and not H['actual']['legal']))
        if c['stratum'].endswith('/ordinary-paid'):
            paid_probability.append(dict(id=c['id'],leg=leg,lane=c['width'],depth=c['depth'],
                inverse_inclusion=1/c['inclusion_given_available'],usable=H['usable'],
                current_kept=None if H['actual'] is None else H['actual']['legal'],
                actual_half_comparison=H['delta']))
        for role,v in row['options'].items():
            x=C.read_branch(c,role);cpu[role]=cpu.get(role,0.)+v['cpu'];camera[x.get('renderer','unverified')]+=1
    lead={k:dict(observed_reaches=len(v),cut_vs_actual_bounce_median_ms=median(z[0] for z in v),
                 original_contacts=sum(z[1] is not None for z in v),
                 remaining_to_original_contact_median_ms=median(z[1] for z in v if z[1] is not None),
                 actual_postbounce_to_contact_median_ms=median(z[2] for z in v if z[2] is not None))
          for k,v in geom.items()}
    d=dict(practice_population=population,non_eligible_reasons=dict(suppressed),paid_probability=paid_probability,
           collection=dict(counts=dict(practice),by_width_depth={k:dict(v) for k,v in splits.items()},
                escalation=dict(skips),timings_cpu_s=cpu,renderers=dict(camera),signed_current_saves=witnesses,source_timing=lead),
           source_hashes={str(f):_hash(f) for f in (G.FRAME,G.PLAN,C.RESULT,C.SENTINEL)})
    if A.MODEL.exists():
        b=_read(A.MODEL)['lessons']
        d['frozen_model']=dict(lessons=len(b),positive=sum(x['value']>0 for x in b),
              by_slice=dict(Counter(f"{x['width']}:{x['depth']}:{'positive' if x['value']>0 else 'zero'}" for x in b)),
              sha256=_hash(A.MODEL))
    if A.ASSESS.exists():
        q=_read(A.ASSESS);B=q['rows'];h=[r for r in B if r['available_coached_save']]
        g=[_read(A.case_file(i))['gate_at_exact_cut'] for i in range(len(B))]
        g=[v for v in g if v is not None]
        d['reused_held']=dict(by_lane_depth=dict(Counter(
            f"{r['lane']}:{r['depth']}:{r['why']}" for r in h)),
            teacher_available_faults=len(h),source_sha256=_hash(A.ASSESS),
            actual_new_paid_powered=[r for r in B if r['actual_current_save']],
            old_reused_saves=sum(r['old_delta']==1 for r in B),
            unchanged_paid_control_losses=[r for r in B if r['stock']['legal'] and r['delta'] is not None and r['delta']<0.],
            exact_cue_ranges={k:[min(v[k] for v in g),max(v[k] for v in g)] for k in (
                'positive_releases','positive_weight','zero_weight','nearest')},
            gate_activated_at_cut=sum(v['enabled'] for v in g),
            gate=q['gate'],advance=q['advance'])
    _write(OUT,d)
    print(d['collection'],flush=True)
    if 'reused_held' in d:print(d['reused_held'],flush=True)


if __name__=='__main__':
    run()
