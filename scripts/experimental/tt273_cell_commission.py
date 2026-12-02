"""Bounded paired native commissioning of the fixed-stock legal-flight atlas."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from time import process_time

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt31_ready import centered
from . import tt263_reactive_commission as prior
from . import tt273_cell_opponent as op

ROOT = op.ROOT
PLAN, OUT = ROOT/'protocol.json', ROOT/'stationary.json.gz'
SEED = 273021226


def seal():
    frame = _read(prior.PLAN)
    if len(frame['fresh']) != 12:
        raise ValueError('Need all twelve prior independent stationary releases')
    rng=np.random.default_rng(SEED)
    strata=np.repeat(op.STRATA,3); rng.shuffle(strata)
    cards=[dict(c,atlas_stratum=str(x)) for c,x in zip(frame['fresh'],strata,strict=True)]
    origin=op.atlas()
    p=dict(schema=op.PROFILE, seed=SEED, ready=frame['ready'], cards=cards, shots=frame['shots'],
           rules=dict(depth_edges=op.DEPTH,total_positive_route_shell_cells=origin.known_library_size,
                      targets={k:[list(c) for c in origin.strata[k]] for k in op.STRATA},
                      finite_patch_m=op.stock.PATCH_RADIUS, independently_originating_programs_each_cell=2,
                      proposals_per_reception=op.SIZE+len(op.old.SECTORS)),
           inputs={str(x):_hash(x) for x in (Path(op.__file__),op.ROUTES,op.ATLAS,prior.PLAN,prior.OUT,*op.OFFER_SOURCES)},
           method='Exactly twelve prior eligible stationary release assignments paired with unchanged original TT263 runs '
                  'and same source shot, seed and fallback portfolio. Interleave target-only hypotheses with the same '
                  'far physics. Each assigned first stratum draws up to three distinct new cells, then may use the '
                  'already authorized original TT263 portfolio before impact. No new motion searches in the near actor. '
                  'Audit all original and experimental incoming paths, including unrelated baseline patch crossings and '
                  'early stationary touch censors. No growing budgets or selected result reruns.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and digest_json(p)!=digest_json(_read(PLAN)):
        raise ValueError('Existing TT273 assignment changed')
    _write(PLAN,p)
    return p


def play(a,c,shot):
    a.launch(shot,card=c); a.partner.reset(seed=c['seed'])
    events=a._contacts; paths=defaultdict(list)
    def capture(incoming):
        before=a._last_hitter==-1 and a._received_bounce
        k=a.rival_returns
        events(incoming)
        if before or (a._last_hitter==-1 and a._received_bounce):
            paths[k if before else a.rival_returns].append([float(a.data.time),*a.ball,*a.velocity,*a.spin])
    a._contacts=capture; t=process_time(); actions=[]
    try:
        u=np.zeros(a.action_size); far=np.zeros(5)
        while not (a.terminated or a.truncated):
            a.exchange(u,far); actions.append(u.tolist())
    finally:
        a._contacts=events
    pos=a.point_placements(); reports=a.partner.reports
    with_shots=[]
    for j,r in enumerate(pos['requested']):
        if r['portfolio']!=op.portfolio(c,j):
            raise ValueError('Real opponent request changed')
        picked=next((q for q in r['portfolio'] if q['rank']==r['selected_index']), None)
        o=pos['delivered'][j] if j<len(pos['delivered']) else None
        context=[q for q in reports if q['leg']==j]
        rec=dict(leg=j, first_stratum=r['portfolio'][0]['stratum'], requested_portfolio=r['portfolio'],
                 considered=[dict(q,stage=e['stage'],time_s=e['time_s']) for e in context for q in e['portfolio_checks']],
                 selected=picked,legal_delivery=o is not None)
        if o:
            far=o['far_contact']; b=o['near_bounce']; t0=far['time']; hit=o['near_contact']
            if r['commit_time_s'] is not None and not r['commit_time_s']<t0:
                raise ValueError('No post-impact substitution permitted')
            sep=next(e['time'] for e in a.events if e['kind']=='separation' and e.get('collider')=='rival_racket' and t0<=e['time']<=b['time'])
            path=np.asarray(paths[j+1]); path=path[path[:,0]<hit['time']-1e-9] if hit else path
            path[:,0]-=sep
            proofs=op.atlas().scan(path)
            focus=op.atlas().screen(path,picked['cell'],picked['target']) if picked and 'cell' in picked else None
            same=next((q['reach_certificate'] for q in reversed(context)
                       if q.get('reach_certificate') and q['time_s']<t0),None)
            witnessed=(op.atlas().screen(path,picked['cell'],picked['target'],only=same['witness_index'])
                       if picked and focus and same and 'cell' in picked else None)
            rec.update(path=path.tolist(), proofs=proofs, exact_selected_cell=focus,
                       exact_same_witness=witnessed, predicted=same, contact_censored=bool(hit))
        with_shots.append(rec)
    return dict(card=c, shot=shot, placements=pos, events=a.events, score=audit(a.events,opening_side=1),
                observations=with_shots, actions=actions, reason=a.reason,cpu_s=process_time()-t)


def scan_archives(paths):
    result=defaultdict(set)
    for path in paths:
        d=_read(path)
        rows=d['rows']
        if isinstance(rows,dict):
            rows=[r for values in rows.values() for r in values]
        for r in rows:
            for offer in r['replies']:
                if offer['legal_delivery']:
                    for proof in op.atlas().scan(offer['search_path']):
                        result[tuple(proof['cell'])].add(r['card']['id'])
    return result


def original_pairs(rows):
    prior_rows = {r['card']['id']:r for r in _read(prior.OUT)['rows']['fresh']}
    pairs=[]
    for r in rows:
        ident=r['card']['id']; previous=prior_rows[ident]
        if previous['card'] != {k:v for k,v in r['card'].items() if k!='atlas_stratum'}:
            raise ValueError('Actual matched release or fallback assignment changed')
        lead = r['observations'][0] if r['observations'] else {}
        paired_before=bool(previous['replies'] and previous['replies'][0]['legal_delivery'])
        paired_after=bool(lead.get('legal_delivery'))
        pairs.append(dict(release=ident, stratum=r['card']['atlas_stratum'], prior_legal_open=paired_before,
                          atlas_legal_open=paired_after, selection=lead.get('selected'),
                          exact_native_events=digest_json(previous['events'])==digest_json(r['events']),
                          old_timed_shells=len({tuple(g['cell']) for q in previous['replies'] if q['legal_delivery']
                                                for g in op.atlas().scan(q['search_path'])})))
    return pairs


def summarize(rows):
    baseline=scan_archives((*op.OFFER_SOURCES,prior.OUT))
    old_stationary=scan_archives((prior.OUT,))
    tested={tuple(cell['cell']):set() for r in rows for q in r['observations'] for cell in q['requested_portfolio'] if 'cell' in cell}
    seen=defaultdict(set); target_proofs=defaultdict(set); tally=defaultdict(Counter)
    for r in rows:
        i=r['card']['id']
        for q in r['observations']:
            s=tally[q['first_stratum']]
            s['requests']+=1; s['legal_delivery']+=q['legal_delivery']; focus=q['selected']
            s['attempted_cell_searches']+=sum(a['sector'].startswith('cell:') for a in q['considered'])
            s['failed_cell_searches']+=sum(a['sector'].startswith('cell:') and not a['accepted'] for a in q['considered'])
            s['committed_cell']+=bool(focus and 'cell' in focus)
            s['legally_delivered_cell']+=bool(focus and 'cell' in focus and q['legal_delivery'])
            s['used_prior_portfolio']+=bool(focus and 'cell' not in focus)
            for a in q['requested_portfolio']:
                if 'cell' in a and any(k['sector']==a['sector'] for k in q['considered']):
                    tested[tuple(a['cell'])].add(i)
            if not q['legal_delivery']:
                continue
            s['early_contact']+=q['contact_censored']; s['exact_selected_cell']+=q['exact_selected_cell'] is not None
            s['same_witness']+=q['exact_same_witness'] is not None
            if q['exact_selected_cell']:
                target_proofs[tuple(q['exact_selected_cell']['cell'])].add(i)
            for x in q['proofs']:
                seen[tuple(x['cell'])].add(i)
    new = set(seen)-set(baseline)
    pairs = original_pairs(rows)
    return dict(paired=pairs, legal_openings=[sum(r['prior_legal_open'] for r in pairs),sum(r['atlas_legal_open'] for r in pairs)],
                matched_identical_referee_tapes=sum(r['exact_native_events'] for r in pairs), attempts_by_stratum={k:dict(v) for k,v in tally.items()},
                prior_stationary_total_shell_cells=len(old_stationary),all_incumbent_full_paths_shell_cells=len(baseline),
                all_incumbent_full_paths_xz_cells=len({k[:2] for k in baseline}), current_shell_cells=len(seen),
                current_xz_cells=len({k[:2] for k in seen}),actual_new_shell_cells=len(new),
                actual_new_xz_cells=len({k[:2] for k in seen}-{k[:2] for k in baseline}),
                exact_target_cells=[dict(cell=list(c),releases=sorted(v),baseline_full_path_previously_seen=c in baseline)
                                   for c,v in sorted(target_proofs.items())],
                actual_new_cells=[dict(cell=list(c),releases=sorted(seen[c]),tt272_old_sampled_cell_xz=c[:2] in op.atlas().seen_xz,
                                       any_previous_full_path_xz=c[:2] in {p[:2] for p in baseline}) for c in sorted(new)],
                tested_draws=[dict(cell=list(c),releases=sorted(v),full_path_seen=c in baseline,physically_earned_now=c in target_proofs)
                              for c,v in sorted(tested.items()) if v])


def run():
    p=seal(); rows=[]
    with centered(p['ready']), closing(op.arena()) as a:
        for c in p['cards']:
            r=play(a,c,p['shots'][str(c['id'])]); rows.append(r)
            first=next(iter(r['observations']),{}); pick=first.get('selected') or {}
            print(c['id'],c['atlas_stratum'],pick.get('sector'),first.get('legal_delivery'),bool(first.get('exact_selected_cell')),r['reason'],flush=True)
    _write(OUT,dict(plan=_hash(PLAN),rows=rows,summary=summarize(rows)))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__); p.add_argument('stage',choices=('seal','run','report')); v=p.parse_args()
    if v.stage == 'report':
        d = _read(OUT)
        if d['plan'] != _hash(PLAN):
            raise ValueError('Assignment does not match native evidence')
        d['summary'] = summarize(d['rows'])
        _write(OUT,d)
    else:
        (seal if v.stage=='seal' else run)()
