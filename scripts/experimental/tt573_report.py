"""Audit all fixed signed trials and distinguish authority from actual choice."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt573_effect_choice as F
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T=F.T;ROOT=T.ROOT


def authority(c,rows):
    base=rows[0];old=base['target'];scorable=[(k,r)for k,r in rows.items()if r['scorable']]
    commands={digest_json(r['actual_suffix'][:5])for k,r in scorable}
    first={digest_json(r['actual_suffix'][0])for k,r in scorable}
    attained=[]
    if len(base['public_suffix'])>5:
        q0=np.asarray(base['public_suffix'][5]['q'])
        attained=[float(np.linalg.norm(np.asarray(r['public_suffix'][5]['q'])[:5]-q0[:5]))for k,r in scorable
                  if len(r['public_suffix'])>5]
    return dict(id=c['id'],width=c['width'],lesson=c['lesson'],leg=c['leg'],baseline=old,
        n_actual=len(rows),n_scorable=len(scorable),legal_options=[k for k,r in scorable if r['target']['legal']],
        paid_and_followed_options=[k for k,r in scorable if r['target']['powered']and r['target']['next_legal']],
        new_legal_options=[k for k,r in scorable if not old['legal']and r['target']['legal']],
        lost_paid_options=[k for k,r in scorable if old['legal']and not r['target']['legal']],
        first_command_distinct=len(first),first5_command_sequences_distinct=len(commands),
        attained5tick_delta_l2_rad_max=max(attained,default=0.),
        native_controls=sum(len(r['actual_suffix'])for r in rows.values()),
        valid_unchanged_old_parity=base.get('old_zero_parity'))


def main():
    p=T.check();held=F.check();practice=[];test=[]
    for c in p['practice']:
        rows={k:_read(T.path(c,k))for k in range(13)}
        practice.append(authority(c,rows))
    for d in held['held']:
        c=d['case'];rows={k:_read(F.dest(c,k))for k in range(13)if F.dest(c,k).exists()}
        r=authority(c,rows);chosen=rows[d['choice']]
        r.update(choice=d['choice'],name=d['name'],chosen=chosen['target'],chosen_scorable=chosen['scorable'],
                 chosen_source=str(F.dest(c,d['choice'])))
        test.append(r)
    proof=_read(ROOT/'signed-witness.json');clocks=[_read(ROOT/f'{prefix}clock-{i}.json')for prefix in ('','held-')for i in range(3)]
    raw=[_read(T.path(c,k))for c in p['practice']for k in range(13)]
    raw.extend(_read(F.dest(d['case'],k))for d in held['held']for k in range(13)if F.dest(d['case'],k).exists())
    duplicates=[_read(ROOT/f'{prefix}restore-proof-{i}.json')for prefix in ('','held-')for i in range(3)]
    out=dict(schema='tt573-first-stage-factual-motor-authority-and-frozen-choice',
        practice_protocol=_hash(T.PLAN),held_protocol=_hash(F.PLAN),practice=practice,held=test,
        denominators=dict(practice_roots=len(practice),practice_options=130,held_roots=9,
            held_options=sum(r['n_actual']for r in test),restore_proofs=len(duplicates),signed_replays=len(proof['proofs'])),
        practice_new_capacity=[r['id']for r in practice if r['new_legal_options']],
        held_new_capacity=[r['id']for r in test if r['new_legal_options']],
        held_chosen_new_paid=[r['id']for r in test if not r['baseline']['legal']and r['chosen']['legal']],
        held_chosen_lost_paid=[r['id']for r in test if r['baseline']['legal']and not r['chosen']['legal']],
        both_signs_and_actual_failures_kept=True,
        scorable=sum(r['scorable']for r in raw),unscorable=sum(not r['scorable']for r in raw),
        costs=dict(main_cpu_s=sum(r['cpu_s']for r in clocks),summed_worker_wall_s=sum(r['wall_s']for r in clocks),
            signed_replay_cpu_s=proof['cpu_s'],signed_replay_wall_s=proof['wall_s'],
            suffix_controls=sum(len(r['actual_suffix'])for r in raw),duplicate_zero_controls=sum(r['controls']for r in duplicates),
            signed_full_prefix_and_suffix_controls=sum(r['controls']for r in proof['proofs']),
            notes='Main worker clocks include prefix acquisition, fresh control/optical computation, zero proof, '
                  'all suffixes and serialization; worker wall is summed concurrent occupancy, not elapsed campaign duration. '
                  'Three signed independent proof controls include replayed original full prefixes. '
                  'Offline fit time is not included in these main physical clocks.'),
        interpretation='New direct motor directions add actual authority on2of5ordinary held states that '
            'zero/paired/absolute never repaired. Both have independently replayed new paid+answered+next '
            'outcomes. The single frozen cue chooser selects0of5andspoil1of4paidcontrols; it fails. '
            'Family best-option capacity cannot be reported as an achieved policy. Nineheld permanently '
            'excluded from expanded64practice and finalnewwhole-gamefits.')
    _write(ROOT/'first-stage-results.json',out)
    print(out['denominators'],out['practice_new_capacity'],out['held_new_capacity'],out['held_chosen_new_paid'],out['held_chosen_lost_paid'],out['costs'])


if __name__=='__main__':main()
