"""Complete identical-start online games for action-local negative motor credit."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic,process_time
from types import SimpleNamespace
from unittest.mock import patch
import os

from . import tt209_action_local_credit as t
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

OUT=t.ROOT/'live.json.gz'
COST=t.ROOT/'cost.json'
PARITY=t.ROOT/'first-point-parity.json'
TT=t.parent.course.campaign.stream.learner
COURSE=TT.course


class Pause(Exception):
    pass


def stripped(notes):
    return [{k:v for k,v in n.items() if k!='extended_negative'} for n in notes]


def run(stage):
    plan=_read(t.PLAN)
    if os.getpriority(os.PRIO_PROCESS,0)!=plan['nice']:
        raise ValueError('Use one nice5 native worker')
    if any(_hash(Path(p))!=h for p,h in plan['sources'].items()):
        raise ValueError('Changed sealed source')
    old=_read(OUT) if OUT.exists() else None
    count=0 if old is None else len(old['rows'])
    if stage=='preflight' and count:
        if not all(_read(PARITY)['checks'].values()):
            raise ValueError('Preflight already failed')
        print('already passed fullpointparity; no repeatednative',flush=True)
        return
    if stage=='run' and (not count or not all(_read(PARITY)['checks'].values())):
        raise ValueError('Need successful complete firstpointparity')
    direct=_read(t.CACHE)+([] if old is None else t.parent.examples(old['rows']))
    extra=[] if old is None else t.extras(old['rows'])
    actors=[]
    def factory(*args,**kwargs):
        player=t.Player(*args,prior_examples=direct,extra_examples=extra,**kwargs)
        actors.append(player)
        return player
    original=t.mpc.play
    baseline=_read(t.BASE)
    history=_read(COST) if COST.exists() else dict(segments=[],actual_controls=0,cpu_s=0.,wall_s=0.)
    cpu,wall=process_time(),monotonic()
    starts=count
    def play(*args,**kwargs):
        nonlocal count
        if stage=='preflight' and count>=1:
            raise Pause()
        if history['cpu_s']+process_time()-cpu>=650 or history['wall_s']+monotonic()-wall>=1800:
            raise Pause('predeclared resourcebound between completegames')
        row=original(*args,**kwargs)
        actor=actors[-1]
        row['extended_credit']=dict(trace=actor.extended_trace,
            reads=actor.uses.extra_reads[actor.extra_read_start:],
            retained_extra=len(actor.uses.extra))
        if count==0:
            expected=baseline['rows'][0]
            fields=('actions','events','score','placements','searches','memory','motor_audit','field_ticks')
            checks={k:digest_json(stripped(row[k]) if k=='searches' else row[k])==digest_json(expected[k]) for k in fields}
            checks['parent_planner_except_cpu']=all(row['planner'].get(k)==v for k,v in expected['planner'].items() if k!='search_cpu_s')
            checks['empty_extra_until_terminal']=len(row['extended_credit']['reads'])==0
            _write(PARITY,dict(protocol=_hash(t.PLAN),baseline=_hash(t.BASE),checks=checks,
                actual_controls=len(row['actions']),score=row['score'],new_extra=t.extras([row])))
            if not all(checks.values()):
                _write(t.ROOT/'failed-parity-tape.json.gz',row)
                raise ValueError('Provenance-only firstfullpoint differs fromTT198')
        count+=1
        print('TT209',count,plan['practice'][count-1]['id'],row['score']['learner'],
            'newnegative',len(t.extras([row])),'directmiss',row['planner'].get('reuse_missed',0),
            'localreads',len(row['extended_credit']['reads']),
            'localslatechanges',sum(v['changed'] for v in row['extended_credit']['reads']),flush=True)
        return row
    a=SimpleNamespace(feeds=Path('/tmp/tt25-rallies.json'),n=24,mode='live',cap=240,deck='practice',
        fresh_practice_draws=True,resume=OUT.exists())
    error=None
    try:
        with patch.object(TT.season,'Player',factory),patch.object(t.mpc,'play',play):
            TT.evaluate(a,t.START,t.PLAN,OUT)
    except Pause as exc:
        error=str(exc) or 'registered pause after firstcompletepoint'
    except Exception as exc:
        error=repr(exc)
        raise
    finally:
        segment=dict(stage=stage,from_game=starts,to_game=count,cpu_s=process_time()-cpu,
            wall_s=monotonic()-wall,stop=error)
        history['segments'].append(segment)
        history['cpu_s']+=segment['cpu_s'];history['wall_s']+=segment['wall_s']
        if OUT.exists():
            current=_read(OUT)
            history['actual_controls']=sum(len(r['actions']) for r in current['rows'])
            history['complete']=len(current['rows'])==24
            history['receipt']=_hash(OUT)
        _write(COST,history)
        print('TT209 clock',segment,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('preflight','run'))
    run(p.parse_args().stage)
