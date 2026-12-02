"""One unannounced return to nominal timing from TT390's acquired delayed endpoint."""
from pathlib import Path
from unittest.mock import patch

from . import tt390_adaptive_direct as primary
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


ROOT=Path('artifacts/tt390_switchback')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
STUDY=primary.study


def path(stage, delay=0):
    if delay!=0:raise ValueError('The one switch-back is to the stock physical plant')
    return ROOT/(stage+'-restored.json.gz')


def source():
    base=primary.seal(); prior=primary.role_name('practice',primary.plant.LAG)
    pr=STUDY.law.h.finished(prior,len(base['practice'])); expected=base['practice']
    if ([c['id'] for c in pr['cards']]!=expected or pr['rows'][-1]['tt390']['estimate_after']!=primary.plant.LAG):
        raise ValueError('Requires the real acquired timing endpoint, not a forced delay parameter')
    last=pr['rows'][-1]['tt390']['timing_after']
    raw=(Path(__file__),primary.PLAN,primary.FITTED,prior,primary.G.weights(prior),
         primary.role_name('practice',0),primary.role_name('held',0),primary.plant.ROOT/'held-pupil-lag0.json.gz')
    plan=dict(pins={str(f):_hash(f) for f in raw},acquired_timing=last,
              start_sample_counter=last['samples'],practice=expected,held=base['held'],
              design='Continue the exact previously acquired delay calibration after an unannounced return to unchanged physical '
                     'timing. Eight actual nominal practice games in their entire original preassigned order. Only the existing '
                     'public command/encoder timing updates run. Then lock timing and play all eight TT388 held starts '
                     'under restored physical timing, comparing them with the same originally frozen nominal pupil. '
                     'No new lag, speed cap, thresholds, retuning, roster, teacher, near planner or withheld-game updates.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=plan:raise ValueError('A fixed switch-back input was modified')
    if not PLAN.exists():_write(PLAN,plan)
    return plan


def commands_equal(a,b):
    return (a['actions']==b['actions'],digest_json(a['events'])==digest_json(b['events']),
            a['tt386']['camera_digest']==b['tt386']['camera_digest'])


def summarize(p):
    delay=p['start_sample_counter'];roles={}; state=p['acquired_timing']; moves=[]
    for stage in ('practice','held'):
        test=path(stage)
        control=primary.role_name('practice',0) if stage=='practice' else primary.plant.ROOT/'held-pupil-lag0.json.gz'
        a=STUDY.law.h.finished(control,len(p[stage])); b=STUDY.law.h.finished(test,len(p[stage]))
        if a['cards']!=b['cards'] or [c['id'] for c in b['cards']]!=p[stage]:raise ValueError('Inexact paired complete assignments')
        comparisons=[]
        for old,new in zip(a['rows'],b['rows'],strict=True):
            learned=new['tt390']; ident=new['shot']['id']; x=learned['timing_before']; y=learned['timing_after']
            if x!=state or (stage=='held' and x!=y) or new['tt389']['delay_s']!=0:
                raise ValueError('Timing reset, wrong plant or held update')
            state=y
            equal,physical,optics=commands_equal(old,new)
            responses=dict(launch=ident,actual_full_scores=[[r['score'][z] for z in ('learner','opponent')] for r in (old,new)],
                           estimate_before=learned['estimate_before'],estimate_after=learned['estimate_after'],
                           informative_samples_since_switch=y['samples']-delay,run=learned['counters'],first_command_difference=
                           next((t for t,(u,v) in enumerate(zip(old['actions'],new['actions'])) if u!=v),None),
                           exact_commands=equal,exact_native_events=physical,exact_public_optics_and_encoders=optics)
            if stage=='practice':
                moves.extend(dict(launch=ident,informative_samples_since_switch=v['sample']-delay,**v) for v in learned['transitions'])
            comparisons.append(responses)
        roles[stage]=dict(comparisons=comparisons,active_updates=stage=='practice',
                          source_sha256=_hash(control),tape_sha256=_hash(test),counter_after=state['samples'])
    rec=dict(protocol_sha256=_hash(PLAN),timing_changes=moves,phases=roles,
             first_recovery=next((m for m in moves if m['to_clock_delay']==0),None),
             last_recovery=next((m for m in reversed(moves) if m['to_clock_delay']==0),None))
    _write(RESULT,rec); print('TT390 switch-back',rec['first_recovery'],rec['last_recovery'],
                       'identical held',sum(all(x[k] for k in ('exact_commands','exact_native_events','exact_public_optics_and_encoders'))
                                            for x in roles['held']['comparisons']),flush=True)
    return rec


def run():
    p=source(); read=primary.Reader
    def continue_or_resume(response, state=None, *, learn=False):
        if state is None:
            if not learn:raise ValueError('Missing actual retained checkpoint')
            state=p['acquired_timing']
        return read(response,state,learn=learn)
    with patch.object(primary,'Reader',continue_or_resume), patch.object(primary,'role_name',path):
        primary.run('practice',0)
        primary.run('held',0)
    return summarize(p)


if __name__=='__main__':run()
