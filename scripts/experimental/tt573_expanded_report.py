"""Summarize all paid matching, harms, effective controls and public provenance."""
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from . import tt573_expanded_course as C,tt573_fit_expanded as fit,tt573_policy as policy
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json


def main():
    p=C.check();rows=[];controls=0;commands=0;visible=0;counts={};classes={};errors=[]
    for c in p['practice']:
        trials=[_read(C.dest(c,k))for k in range(13)];zero=trials[0];b=zero['target'];changes=[]
        for k,z in enumerate(trials):
            if z['protocol']!=_hash(C.PLAN)or z['cut']!=zero['cut']:raise ValueError('Wrong completed matched trial')
            if not z['scorable']:errors.append((c['id'],k))
            if not(len(z['command_trace'])==len(z['public_suffix'])==len(z['actual_suffix'])):raise ValueError('Control trace lengths differ')
            for a,o,u in zip(z['command_trace'],z['public_suffix'],z['actual_suffix'],strict=True):
                if a['t']!=o['t']or a['issued']!=u:raise ValueError('Actual command is not aligned to its public sample')
                if not np.array_equal(np.asarray(a['actual_delta']),np.asarray(a['issued'])-np.asarray(a['base'])):
                    raise ValueError('Effective current correction is not exact')
                commands+=1;visible+=o['x']is not None
            q=z['target'];gain=C.F.credit.grade(zero,z);counts[k]=counts.get(k,Counter())
            counts[k].update(dict(current_gain=int(not b['legal']and q['legal']),current_loss=int(b['legal']and not q['legal']),
                actual_current_paid=int(q['legal']),actual_powered=int(q['powered']),
                following_gain=int(b['legal']and q['legal']and b['next_legal']is False and q['next_legal']is True),
                following_loss=int(b['legal']and q['legal']and b['next_legal']is True and q['next_legal']is False),
                public_exit_available=int(z['departure']is not None)))
            changes.append(dict(option=k,legal=q['legal'],powered=q['powered'],following=q['next_legal'],paired_gain=gain,
                public_departure=z['departure'],controls=len(z['actual_suffix']),
                effective_change_peak=max((max(abs(v)for v in a['actual_delta'])for a in z['command_trace']),default=0.)))
            controls+=len(z['actual_suffix'])
        unique=len({digest_json(z['actual_suffix'][:5])for z in trials})
        at5=[np.linalg.norm(np.asarray(z['public_suffix'][5]['q'])[:5]-np.asarray(zero['public_suffix'][5]['q'])[:5])
             for z in trials if len(z['public_suffix'])>5 and len(zero['public_suffix'])>5]
        r=dict(case=c,id=c['id'],zero=b,options=changes,first5_sequences_distinct=unique,
            attained5tick_delta_max_rad=float(max(at5,default=0.)),
            new_paid=[k for k,z in enumerate(trials)if not b['legal']and z['target']['legal']],
            new_paid_and_next=[k for k,z in enumerate(trials)if not b['legal']and z['target']['powered']and z['target']['next_legal']],
            paid_vulnerable=[k for k,z in enumerate(trials)if b['legal']and not z['target']['legal']])
        rows.append(r)
    if errors:raise ValueError(f'Unresolved factual comparisons:{errors}')
    clocks=[_read(C.OUT/f'clock-{i}.json')for i in range(3)]
    prefixes=[_read(C.OUT/f"prefix-{c['index']:03}.json")for c in p['practice']]
    proofs=[_read(C.OUT/f'restore-proof-{i}.json')for i in range(3)]
    by={}
    for group in ('all','ordinary','deep_paid','actual_fault'):
        rr=rows if group=='all'else[r for r in rows if r['case']['lesson']==group]
        by[group]=dict(roots=len(rr),zero_paid=sum(r['zero']['legal']for r in rr),zero_fault=sum(not r['zero']['legal']for r in rr),
            new_family_paid=sum(bool(r['new_paid'])for r in rr),new_family_paid_and_next=sum(bool(r['new_paid_and_next'])for r in rr),
            paid_vulnerable=sum(bool(r['paid_vulnerable'])for r in rr),
            by_width={w:dict(roots=sum(r['case']['width']==w for r in rr),
                zero_paid=sum(r['zero']['legal']for r in rr if r['case']['width']==w),
                repaired=sum(bool(r['new_paid'])for r in rr if r['case']['width']==w),
                vulnerable=sum(bool(r['paid_vulnerable'])for r in rr if r['case']['width']==w))for w in C.A.WIDTHS})
    out=dict(protocol=_hash(C.PLAN),rows=rows,summary=by,options={str(k):dict(name=C.T.NAMES[k],**v)for k,v in counts.items()},
        provenance=dict(target_releases=len({r['id']for r in rows}),source_games=len({r['case']['parent_id']for r in rows}),
            recent_pupil_states=sum(r['case']['recent']for r in rows),ordinary_tt553_states=sum(not r['case']['recent']for r in rows),
            all_same_cut=True,all_controls_exactly_aligned=commands,public_nonempty=visible,all_trials_scorable=832),
        costs=dict(cpu_s=sum(v['cpu_s']for v in clocks),summed_worker_wall_s=sum(v['wall_s']for v in clocks),
            concurrent_worker_wall_max_s=max(v['wall_s']for v in clocks),actual_suffix_controls=controls,
            prefix_controls=sum(v['cut']['t']for v in prefixes),prefix_cpu_s=sum(v['prefix_cpu_s']for v in prefixes),
            duplicate_zero_controls=sum(v['controls']for v in proofs),duplicate_zero_cpu_s=sum(v['cpu_s']for v in proofs)),
        effect_authority=dict(first5_distinct_min=min(r['first5_sequences_distinct']for r in rows),
            first5_distinct_median=median(r['first5_sequences_distinct']for r in rows),
            attained5tick_delta_max_rad_median=median(r['attained5tick_delta_max_rad']for r in rows)),
        interpretation='Family capacity is a best-tested-action training diagnostic, never an autonomous score. '
            'An ordinary source may be paid under its old source policy but fail under newly actual zero; '
            'all stated gains and losses use the actual shared-state TT553 zero, not that earlier source label. '
            'No hidden trace quantity is used in these option selectors. Full-game evidence reported separately.')
    if fit.MODEL.exists():
        m=_read(fit.MODEL);public=policy.PublicFeatures();chosen=[]
        for r in rows:
            z=_read(C.dest(r['case'],0));v=C.F.predict(m['trees'],public.rows(z['cut']));v[0]=0.;k=int(np.argmax(v))
            chosen.append(dict(id=r['id'],option=k,name=C.T.NAMES[k],actual=r['options'][k]))
        out['in_sample_chosen']=chosen
        out['in_sample_chosen_scope']='Same-training-roots fit check only; no generalization evidence.'
    _write(C.ROOT/'expanded-results.json',out)
    print(out['summary'],out['costs'],out['effect_authority'],flush=True)


if __name__=='__main__':main()
