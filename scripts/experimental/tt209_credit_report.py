"""Independent outcome, motor-credit and cost audit for the TT209 course."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt209_action_local_credit as t
from . import tt209_native_credit as native
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent import draw
from .tt111_course_report import summarize
from .tt49_cumulative_memory import load_rows
from .tt125_first_three import previous_states


def report():
    plan=_read(t.PLAN)
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):
        raise ValueError('Changed sealed source')
    doc=_read(native.OUT)
    base=_read(t.BASE)
    rows=doc['rows']
    if len(rows)!=24 or doc['cards']!=plan['practice'] or base['cards']!=doc['cards']:
        raise ValueError('Incomplete or selected game roster')
    if rows[0]['memory']['before']!=base['rows'][0]['memory']['before']:
        raise ValueError('Different attained initial motor bank')
    if not all(_read(native.PARITY)['checks'].values()):
        raise ValueError('Firstfullpoint instrumented stockparity failed')
    with np.load(native.OUT.with_suffix('').with_suffix('.npz')) as current, np.load(t.BASE.with_suffix('').with_suffix('.npz')) as old_bank:
        final_array_equal={k:np.array_equal(current[k],old_bank[k]) for k in ('states','goals','tags','serial')}
    previous=_read(t.START)['rows'][-1]['memory']['after']
    acquisitions=[]
    mid=native.OUT.with_name('live-12.json.gz')
    with np.load(mid.with_suffix('').with_suffix('.npz')) as bank:
        midpoint_serial=int(bank['serial'])
    later_banks={}
    for i,bank in enumerate(previous_states(load_rows(mid),load_rows(native.OUT),rows[12:],midpoint_serial),12):
        if t.extras([rows[i]]):
            later_banks[i]=bank
    coverage=[]
    slates=0
    local_reads=0
    true_misses=0
    action_roundoff=0.
    exact_games=[]
    rejected=Counter()
    for i,(card,row) in enumerate(zip(doc['cards'],rows,strict=True)):
        if row['memory']['before']!=previous:
            raise ValueError('Broken carried motor history')
        previous=row['memory']['after']
        if audit(row['events'],opening_side=1)!=row['score']:
            raise ValueError('Actual official reward changed')
        if any(req['target']!=list(draw(card,j,'random',None)[0]) or req['draw']!='random'
               for j,req in enumerate(row['placements']['requested'])):
            raise ValueError('Physical continuouslyrandom opponent changed')
        labels=t.extras([row])
        direct=t.parent.examples([row])
        misses=[v for v in row['placements']['delivered'] if v.get('near_bounce') and not v['near_landed']]
        true_misses+=len(misses)
        if len(labels)>1 or (labels and not misses):
            raise ValueError('Not one extra association from a real terminal ownmiss')
        if labels and any(not v['paid'] for v in direct):
            raise ValueError('Extra credit duplicated the intact parent directnegative')
        if row['planner'].get('actual_miss_callbacks'):
            if labels:
                rejected['admitted_extra_negative']+=1
            elif any(not v['paid'] for v in direct):
                rejected['intact_parent_direct_negative']+=1
            else:
                tr=row['extended_credit']['trace']
                last=tr[-1] if tr else None
                if last is None or last['motion'] is None:
                    rejected['no_final_earned_root']+=1
                elif not last['acquired_three']:
                    rejected['fewer_than_three_owned_commands']+=1
                elif not last['similar']:
                    rejected['early_commands_not_close_or_not_moving']+=1
                else:
                    rejected['other_admission_bound']+=1
        for item in labels:
            tick=item['issued_tick']
            actual=np.asarray(row['actions'][tick:tick+t.K])[:,:5]
            recorded=np.asarray(item['actual_rates'])
            discrepancy=float(np.max(abs(actual-recorded)))
            action_roundoff=max(action_roundoff,discrepancy)
            # Nominal micro-step multiplication and outer control-dt division
            # form the same fixed stride with at most floating-point roundoff.
            if not np.allclose(actual,recorded,rtol=0.,atol=1.e-14):
                raise ValueError('Negative credited an unissued command')
            if t.parent.signature(item['root_goals'])!=item['motion']:
                raise ValueError('Ancestral earnedroot hash changed')
            if i not in later_banks:
                raise ValueError('Missing independently reconstructed acquiredroot bank')
            owners=[tag for _,goals,tag in later_banks[i] if t.parent.signature(goals)==item['motion']]
            if not owners or any(tag[0]!='live' for tag in owners):
                raise ValueError('Negative credited an ancestor absent from actually earnedmemory')
            yes,rms,peak=t.close_actions(actual,np.asarray(item['root_rates']))
            if (not yes or np.max(abs(actual))<.05 or item['paid'] or
                abs(rms-item['acquisition_action_rms'])>1.e-14 or abs(peak-item['acquisition_action_max'])>1.e-14 or
                not 0<=item['credit_tick']-tick<=t.TTL or item['ancestry'][0]!='credited'):
                raise ValueError('Actual action/body ancestry admission failed')
            note=next(n for n in row['searches'] if n['tick']==tick)
            trace=next(n for n in row['extended_credit']['trace'] if n['tick']==tick)
            if trace['motion']!=item['motion'] or trace['ancestry']!=item['ancestry'] or not trace['similar']:
                raise ValueError('Negative ancestry did not belong to actual acceptedmotion')
            acquisitions.append(dict(slot=i,release=card['id'],serial_context_only=True,
                terminal=row['events'][-1],actual_game_own=row['score']['learner'],
                chosen=note.get('chosen'),prepared=note.get('prepare'),earned_root_tags=owners,**item))
        for view in row['extended_credit']['reads']:
            if view['chosen'][:2]!=view['baseline'][:2] or len(view['chosen'])!=len(view['baseline']):
                raise ValueError('Protected roots or same candidate budget changed')
            if any(v['distance']>2.5 or v['action_rms']>t.ACTION_RMS or v['action_max']>t.ACTION_MAX
                   for v in view['weighted']):
                raise ValueError('Local readout used unsupported additionalnegative')
        local_reads+=len(row['extended_credit']['reads'])
        slates+=sum(v['changed'] for v in row['extended_credit']['reads'])
        coverage.append(dict(slot=i,release=card['id'],own=row['score']['learner'],actual_misses=len(misses),
            direct_positive=sum(v['paid'] for v in direct),direct_negative=sum(not v['paid'] for v in direct),
            extra_negative=len(labels),rooted_three=row['planner'].get('rooted_three_command',0),
            rooted_similar=row['planner'].get('rooted_similar_command',0),
            local_reads=len(row['extended_credit']['reads']),local_slate_changes=sum(v['changed'] for v in row['extended_credit']['reads'])))
        old=base['rows'][i]
        exact_games.append(dict(slot=i,release=card['id'],checks={k:
            digest_json(native.stripped(row[k]) if k=='searches' else row[k])==digest_json(old[k])
            for k in ('actions','events','score','placements','searches','memory','motor_audit','field_ticks')}))
    metrics={name:summarize(doc['cards'],data) for name,data in [('tt198_same_start',base['rows']),('local_credit',rows)]}
    paired=t.parent.course.campaign.compare(doc['cards'],base['rows'],rows)
    cost=_read(native.COST)
    controls=sum(len(r['actions']) for r in rows)
    if controls!=cost['actual_controls'] or not cost['complete'] or cost['receipt']!=_hash(native.OUT):
        raise ValueError('Actual controls/clocks incomplete')
    extras_total=sum(v['extra_negative'] for v in coverage)
    direct_negative=sum(v['direct_negative'] for v in coverage)
    additional=[]
    for i,(a,b) in enumerate(zip(base['rows'],rows,strict=True)):
        offers=[]
        for x,y in zip(a['placements']['delivered'],b['placements']['delivered']):
            same=all(x[k]==y[k] for k in ('far_contact','near_bounce'))
            if same and bool(x['near_landed'])!=bool(y['near_landed']):
                leg=y['leg']
                after=b['placements']['delivered']
                answered=bool(y['near_landed'] and len(after)>leg+1 and after[leg+1]['near_bounce'])
                offers.append(dict(leg=leg,old_paid=bool(x['near_landed']),new_paid=bool(y['near_landed']),
                    new_answered=answered,old_contact=x['near_contact'],new_contact=y['near_contact']))
        if offers:
            additional.append(dict(slot=i,release=doc['cards'][i]['id'],flips=offers))
    result=dict(protocol=_hash(t.PLAN),receipt=_hash(native.OUT),baseline=_hash(t.BASE),metrics=metrics,paired=paired,
        coverage=coverage,actual_misses=true_misses,direct_negative=direct_negative,extra_negative=extras_total,
        total_negative=direct_negative+extras_total,actual_added_associations=acquisitions,
        ancestor_paths=dict(Counter('>'.join(v['ancestry']) for v in acquisitions)),
        local_read_queries=local_reads,local_slate_changes=slates,exact_shared_payment_flips=additional,
        each_game_exact_parent_control=exact_games,
        final_motor_arrays_exact_parent=final_array_equal,terminal_credit_admission=dict(rejected),
        maximum_early_command_recomputation_roundoff=action_roundoff,
        first_fullpoint_parity=_read(native.PARITY),cost=cost,
        cost_scope='Nativeworker clocks begin afterPythonmoduleimports and includeconstructor setup, completepoints, checkpointing and the registeredpause closure. Offlinearchive scans/reports/syntheticchecks issue0actualcontrols and are not included or separatelymetred here. Historicalsource/controlcosts remain separate.',
        positive_result_requires_followup=bool(metrics['local_credit']['own']>metrics['tt198_same_start']['own'] and
            any(v['new_paid'] and v['new_answered'] for r in additional for v in r['flips'])),
        limits='Online outcomes from24previouslyassignedTT204 streams, sameattainedTT198motor/direct-labelstart. Allnewnegatives originateonlyfromowncourse, extratableinitiallyempty. Additionalnegativeisbounded associationforactuallyissued ancestorlikeearlycommands, notproofthatone rootcausedthewholemiss. Allparentdirectlabels and ownpaidmotorupdatescontinue. Afterfirstdivergence, acquiredmotorbanks and laterphysicalballs maydiffer. Sharedarrivals+answersreportedseparately; newflipneedsindependentnativeproofandlabelablation beforecausalclaim. No held95percent or newrecordclaim.')
    _write(t.ROOT/'summary.json',result)
    print('TT209 total', {k:v['own'] for k,v in metrics.items()},'misses',true_misses,'direct',direct_negative,
        'extra',extras_total,'slates',slates,'sharedflips',additional)


if __name__=='__main__':
    report()
