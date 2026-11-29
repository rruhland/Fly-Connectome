"""Independent zero-step audit of the actual TT201 stopping-state screen."""
from pathlib import Path

import numpy as np

from . import tt201_outbound_stop as t
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent import draw


def report():
    p, d, src = _read(t.PLAN), _read(t.OUT), _read(t.SOURCE)
    if d['protocol'] != _hash(t.PLAN):
        raise ValueError('Changed protocol')
    if any(_hash(Path(k)) != v for k,v in p['sources'].items()):
        raise ValueError('Frozen policy or source changed')
    if not d['complete']:
        raise ValueError('Incomplete practice is not qualified')
    if [r['case'] for r in d['rows']] != p['practice']:
        raise ValueError('Selected or missing context')
    names = [v['name'] for v in p['candidates']]
    frozen_memory = _read(t.SEASON.CARRY)['rows'][-1]['memory']['after']
    controls, photos, cases, all_utility = 0, 0, [], []
    for rec in d['rows']:
        if list(rec['arms']) != names or not rec['prefix_exact']:
            raise ValueError('Missing balanced causal probe or prefix parity')
        controls += rec['prefix_controls']
        photos += rec['prefix_photos']
        card = src['cards'][rec['case']['index']]
        old = src['rows'][rec['case']['index']]
        zero = rec['arms']['zero']
        if rec['prefix_controls']!=rec['fork'] or rec['prefix_photos']!=sum(k%2==0 for k in range(rec['fork']+1)):
            raise ValueError('Prefix camera/control accounting changed')
        table = {}
        for candidate in p['candidates']:
            name = candidate['name']
            row = rec['arms'][name]
            if row['weights'] != candidate['weights']:
                raise ValueError('Action weights changed')
            if (row['memory']!=frozen_memory or row['actions'][:rec['fork']]!=zero['actions'][:rec['fork']] or
                row['tail_controls']!=len(row['actions'])-rec['fork'] or
                row['photos']!=sum(k%2==0 for k in range(rec['fork']+1,len(row['actions'])))):
                raise ValueError('Frozen weights, common prefix or paid suffix cadence changed')
            if not np.isfinite(row['actions']).all() or np.max(np.abs(row['actions']))>.80000000001:
                raise ValueError('An actual issued action exceeded original motor bounds')
            if row['censored']:
                raise ValueError('An uncompleted return was called failure')
            if audit(row['events'], opening_side=1) != row['score']:
                raise ValueError('Actual referee score changed')
            if any(z['target'] != list(draw(card,j,'random',None)[0]) or z['draw']!='random'
                   for j,z in enumerate(row['placements']['requested'])):
                raise ValueError('Changed physical partner law')
            t.matched(row,zero,old,rec['case']['leg'])
            if not all(row['same_next_arrival_exact'].values()):
                raise ValueError('Incoming was merely numerically close rather than exact')
            offer = row['placements']['delivered'][rec['case']['leg']]
            paid = bool(offer['near_landed'])
            delivered = row['placements']['delivered']
            answered = bool(paid and len(delivered)>rec['case']['leg']+1 and delivered[rec['case']['leg']+1]['near_bounce'])
            if row['paid'] != paid or row['answered'] != answered:
                raise ValueError('Paid/answered target reconstructed incorrectly')
            opened = next(v for v in row['stopping'] if v['tick']==rec['fork'])
            goal = np.asarray(opened['stopping_displacement'])
            if np.max(abs(goal)) > p['span']+1.e-15:
                raise ValueError('Public stopping displacement exceeded fixed span')
            changed = row['changed']
            handoff = opened.get('handoff')
            delta = []
            for move in changed:
                if not np.isfinite(move['actual']).all() or np.max(np.abs(move['actual']))>.80000000001:
                    raise ValueError('Changed original signed motor bound')
                if move['actual'][5] != move['ordinary_same_state'][5]:
                    raise ValueError('Changed grip')
                delta.append(np.asarray(move['actual'])[:5]-np.asarray(move['ordinary_same_state'])[:5])
            controls += row['tail_controls']; photos += row['photos']
            q_at_handoff = None if handoff is None else handoff['q']
            zero_open = next(v for v in zero['stopping'] if v['tick']==rec['fork'])
            zero_handoff = zero_open.get('handoff')
            separation = None
            if handoff and zero_handoff:
                separation = float(np.max(abs(np.asarray(q_at_handoff)[:5]-np.asarray(zero_handoff['q'])[:5])))
            own_contact = next((v for v in row['contact_body'] if v['event'].get('side')==1),None)
            zero_contact = next((v for v in zero['contact_body'] if v['event'].get('side')==1),None)
            physical_contact_change = None
            if own_contact and zero_contact:
                physical_contact_change = dict(
                    joint_position_max_radians=float(np.max(abs(np.asarray(own_contact['q'])-zero_contact['q']))),
                    joint_velocity_max_radians_per_second=float(np.max(abs(np.asarray(own_contact['dq'])-zero_contact['dq']))))
            length = min(len(row['actions']),len(zero['actions']))
            late_difference = None
            if handoff and length>handoff['tick']+15:
                start = handoff['tick']+15
                delta_late = np.asarray(row['actions'][start:length])-np.asarray(zero['actions'][start:length])
                late_difference = float(np.sqrt(np.mean(delta_late**2)))
            utility = float(paid)+.4*float(answered)
            nonretained_rms = None
            if delta:
                axis = np.flatnonzero(np.asarray(candidate['weights']))
                if len(axis)==1:
                    remainder = np.asarray(delta).copy(); remainder[:,axis[0]] = 0.
                    nonretained_rms = float(np.sqrt(np.mean(remainder**2)))
            table[name] = dict(paid=paid,answered=answered,touch=row['touch'],utility=utility,
                utility_vs_stock=utility-(float(zero['paid'])+.4*float(zero['answered'])),
                exact_incoming=True,first_changed_tick=row['first_changed_tick'],changed_clocks=len(changed),
                rate_difference_rms=float(np.sqrt(np.mean(np.asarray(delta)**2))) if delta else 0.,
                public_stopping_displacement=goal.tolist(),target=opened.get('target'),
                route_guard_rejected=opened['guard_rejected'],handoff=handoff,
                handoff_q_separation_from_stock=separation,
                subsequent_physical_contact_change=physical_contact_change,
                command_difference_rms_at_least_250ms_after_handoff=late_difference)
            table[name]['nonretained_axis_command_difference_rms'] = nonretained_rms
        cases.append(dict(case=rec['case'],cue=rec['fork'],arms=table))
        all_utility.append(table)
    if controls!=d['actual_controls'] or photos!=d['photos']:
        raise ValueError('Cloned prefix/suffix actual cost accounting changed')
    utility = {name:dict(own_payments=sum(v[name]['paid'] for v in all_utility),
        answers=sum(v[name]['answered'] for v in all_utility),
        low_paid_answered=sum(v['arms'][name]['paid'] and v['arms'][name]['answered'] for v in cases if 'low' in v['case']['role']),
        routine_losses=sum(v['arms'][name]['utility_vs_stock']<0 for v in cases if 'routine' in v['case']['role']))
        for name in names}
    output = dict(protocol=_hash(t.PLAN),receipt=_hash(t.OUT),complete=True,cases=cases,by_candidate=utility,
        individual_low_paid_answered_gains=d['individual_low_paid_answered_gains'],next_stage=d['next_stage'],
        actual_controls=controls,actual_stereo_exposures=photos,cpu_seconds=d['cpu_s'],wall_seconds=d['wall_s'],
        new_native_steps_for_this_report=0,
        scope='Eleven balanced actual suffixes on each of four intentionally chosen development next balls. Prefix charged once/context, all independent branch suffixes charged. Stock motor memory frozen, cameras and ownbody feedback ordinary, same physical nextarrival exact. Native snapshots/outcome/body logs are evaluator scaffolds, not policy inputs. Nonzero probes use a common fivejoint home+w*encoderstoppingdelta endpoint; unretained joints explicitly targethome, which can also suppress normal rawfield followthrough. A signed pair shares that endpoint scaffold but is not a pure additive singlejoint intervention relative to stock. This is a reward-bearing actionfamily feasibility screen; without a causal low paid+answered gain, no fitted learner or independent reserve evaluation is claimed.')
    _write(t.ROOT/'summary.json',output)
    print('TT201 audited',utility,'cost',controls,d['cpu_s'],d['wall_s'])


if __name__=='__main__':
    report()
