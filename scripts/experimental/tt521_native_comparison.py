"""Five known-development counterfactuals, fixed dose and reference architecture."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic,process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt516_tilt_trials as study
from . import tt521_shadow_reference as shadow
from . import tt521_reference_audit as audit
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=audit.ROOT
PLAN=ROOT/'native.protocol.json'


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(parents=True,exist_ok=True)
    cases=[]
    for i in audit.INDICES:
        path=study.OUT/f'{i:02d}.json.gz';d=_read(path)
        cases.append(dict(index=i,case=d['case'],source=str(path),sha256=_hash(path)))
    pins=[Path(__file__),Path(shadow.__file__),study.RULE,study.C.CORPUS,
        Path(study.__file__),Path(study.C.__file__),Path(shadow.action.__file__),
        shadow.action.stock.WEIGHTS,shadow.action.stock.base.ROOT/'residual.npz',
        ROOT/'factual-reference-audit.json']
    p=dict(schema='tt521_same-dose_shadow-reference_v1',cases=cases,dose=.04,
        pins={str(f):_hash(f)for f in pins},core=1,niceness=6,
        input='Real current q/vision. Nominal feedback reads its own untilted clipped/slew-advanced reference, initialized to actual ref at cut. Tilted actual command always uses actual ref and true joint/slew bounds.',
        handoff='First observed outward vy>.7 or external mode disable synchronizes internal nominal accumulator to true current ref before ordinary feedback. No physical state/ref assignment. Next commands obey original slew rails.',
        comparison='Paid8657 original tilt loss, paid3043 retained control first; then known rescues5562,8618,12979. No new holdout claims. Repeat0 and unchanged+.04 exactly against archived actual public/action/events/placements. Extra shadow0 on8657 must also match.',
        fail_fast='Do not proceed to3 rescued development receipts if shadow loses paid3043, or if both paid cases have no material actual command difference>.03 relative unchanged tilt. No other dose/window/observer adjustment.',
        primary='Actual target legal/answered and actual next stock return, protected loss vs restored gain. Paired contact geometry secondary. No new acquisition selection or classifier fit.')
    _write(PLAN,p);return p


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('TT521 frozen input changed')
    for c in p['cases']:
        if _hash(Path(c['source']))!=c['sha256']:raise ValueError('Existing actual contrast changed')
    return p


def native():
    p=check();os.sched_setaffinity(0,{1});os.nice(max(0,6-os.getpriority(os.PRIO_PROCESS,0)))
    wall,cpu=monotonic(),process_time();study.C.worker((1,))
    corpus={r['key']:r for r in _read(study.C.CORPUS)['rows']};summaries=[]
    for position,c in enumerate(p['cases']):
        case=c['case'];w=corpus[case['key']];old=_read(Path(c['source']))
        dest=ROOT/f"case-{case['id']}.json.gz"
        with patch.object(study.M.C.core,'draw',study.family_law(w)),study.C.NEAR.local.partner.enabled([]):
            snapshot=study.prepare(w,case);branches={}
            for role,amount in [('stock',0.),('coupled',.04),*([('shadow_zero',0.)]if position==0 else []),('shadow',.04)]:
                if role.startswith('shadow'):
                    with patch.object(study.tilt,'clone',shadow.clone):got=study.branch(w,case,snapshot,amount)
                else:got=study.branch(w,case,snapshot,amount)
                if role in('stock','coupled','shadow_zero'):
                    reference=next(b for b in old['branches']if b['amount']==amount)
                    fields=('public','events','placements')
                    if any(digest_json(got[k])!=digest_json(reference[k])for k in fields):
                        raise ValueError(f'Known native/public comparator changed {case["id"]}/{role}')
                branches[role]=got
                _write(ROOT/f"branch-{case['id']}-{role}.json.gz",dict(case=case,branch=got))
                print(case['id'],role,got['target'],got['next_own'],flush=True)
        original=branches['coupled'];changed=branches['shadow']
        n=min(len(original['public']),len(changed['public']))
        same0=original['public'][0]['x']==changed['public'][0]['x']and original['public'][0]['q']==changed['public'][0]['q']and original['public'][0]['ref']==changed['public'][0]['ref']
        metrics=study.compare(branches['stock'],changed)
        metric_coupled=study.compare(branches['stock'],original)
        delta=max((max(abs(np.asarray(original['public'][i]['u'])-changed['public'][i]['u']))for i in range(n)),default=0.)
        handoffs=[m for m in changed['moves']if m.get('handoff_to_actual_reference')]
        summary=dict(index=case['index'],id=case['id'],stock=branches['stock']['target'],
            coupled=original['target'],shadow=changed['target'],coupled_next=original['next_own'],shadow_next=changed['next_own'],
            same_actual_cut=same0,same_actual_incoming=metrics['same_incoming'],
            shadow_vs_stock=metrics,coupled_vs_stock=metric_coupled,
            maximum_coupled_shadow_command_difference=float(delta),handoffs=handoffs,
            prefix_cpu_s=snapshot['prefix_cpu_s'],branch_cpu_s=sum(b['cpu_s']for b in branches.values()))
        summaries.append(summary);_write(dest,dict(case=case,summary=summary,branches=branches))
        _write(ROOT/'native-progress.json',dict(rows=summaries))
        if position==1:
            bad=not changed['target']or not changed['target']['legal']
            silent=all(r['maximum_coupled_shadow_command_difference']<=.03 for r in summaries)
            if bad or silent:
                _write(ROOT/'native-stop.json',dict(reason='Paid3043 lost'if bad else 'No material intervention change',completed_cases=2))
                break
    _write(ROOT/'native-results.json',dict(protocol_sha256=_hash(PLAN),rows=summaries,
        cpu_s=process_time()-cpu,wall_s=monotonic()-wall,new_independent_performance_draws=0,
        fixed_known_development_cases=True))


def parity():
    rails=_read(Path('artifacts/tt499_predictive_state/static-geometry.json'))
    stride,lo,hi=[np.asarray(rails[k])for k in ('stride','low','high')]
    packets=_read(Path('artifacts/tt504_current_effects/native-10151.json.gz'))['public'][:1000]
    original=shadow.action.Player();new=shadow.Player();ref=np.asarray(packets[0]['ref']);active=False;enabled=0
    for row in packets:
        x=None if row['x']is None else np.asarray(row['x']);q=np.asarray(row['q'])
        if not active and x is not None and x[4]<-1.:
            original.configure('tilt',0.);new.configure('tilt',0.);active=True;enabled+=1
        if x is not None and x[4]>.7:active=False
        u=original.command(x,q,ref,stride,lo,hi);v=new.command(x,q,ref,stride,lo,hi)
        if not np.array_equal(u,v):raise ValueError('Zero-dose reference architecture changed exact command')
        ref=np.clip(ref+stride*u,lo,hi)
    _write(ROOT/'zero-dose-command-parity.json',dict(controls=len(packets),active_receives=enabled,
        commands_bitwise_equal=True,actual_physics_played=False,observations_from_archived_plant=True,
        own_reference_advanced_by_matched_commands=True))


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('mode',choices=('seal','parity','native'));args=parser.parse_args()
    if args.mode=='seal':seal()
    elif args.mode=='parity':parity()
    else:
        w,c=monotonic(),process_time()
        try:native()
        finally:
            _write(ROOT/'native-attempt-clock.json',dict(cpu_s=process_time()-c,wall_s=monotonic()-w))
