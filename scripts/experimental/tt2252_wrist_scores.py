"""Recount wrist games, isolate direct decisions and compare frozen commands."""
from pathlib import Path
from statistics import median
import sys

if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2251_wrist_streaks as study, tt1487_wrist_review as prior, tt2253_wrist_replay as replay
from .tt4_transfer_trial import _read, _write, _hash

G, P = study.G, study.pilot
SUMMARY = study.ROOT/'summary.json'


def compare(game, evidence, state):
    actor = P.player()
    actor.restore(state)
    frozen = G.pairs.trial.practice.Look(_read(G.pairs.trial.practice.FIT)['pose'],
                                        checkpoint=G.pairs.START, frozen=True)
    stride,lo,hi = map(np.asarray,evidence['limits'])
    onset, change = [], None
    for j,(p,r) in enumerate(zip(game['points'],evidence['records'],strict=True)):
        assert p['rgb']==r['rgb']
        ref = np.array(_read(G.panel.C.S.C.NEAR.source.PLAN)['ready'])
        actor.begin_point()
        if change is None:
            frozen.begin_point()
        awards = {e['step']:e['side'] for e in p['events'] if e['kind']=='legal_return'}
        rows = study.W.optical.replay(r['packets'],r['stock'])
        ticks = zip(p['actions'],p['trace'],r['encoders'],rows,strict=True)
        for t,(u,g,q,row) in enumerate(ticks):
            x = row['estimates']['retained']
            assert x==g['estimates']['retained']
            waiting = actor.move is None
            q = np.asarray(q)
            assert np.array_equal(actor.step(x,q,ref),u)
            if change is None and not np.array_equal(frozen.step(x,q,ref),u):
                change = [j,t]
            if waiting and actor.move is not None:
                delta = np.subtract(x,g['evaluation'])
                onset.append(dict(point=j,tick=t,error=delta.tolist(),
                                  mm=float(np.linalg.norm(delta[:3])*1000)))
            ref = np.clip(ref+stride*u,lo,hi)
            if t+1 in awards:
                actor.on_return(awards[t+1])
                if change is None:
                    frozen.on_return(awards[t+1])
        if p['reason']=='arm_fault':
            actor.on_arm_failure()
            if change is None:
                frozen.on_arm_failure()
    assert actor.checkpoint()==game['end']
    if change is None:
        assert frozen.checkpoint()==_read(G.pairs.START)
    return change,onset


def inspect(panel):
    fresh = panel is study
    deck = panel.checked()
    rows = []
    for i in range(G.N):
        path = panel.path(i)
        g = _read(path)
        r = _read(study.evidence(i)) if fresh else g
        state = study.start(i) if fresh else _read(G.pairs.START)
        assert g['before']==G.panel.digest_json(state)
        assert g['index']==i and g['protocol']==_hash(panel.PLAN)
        assert g['fit']==_hash(P.FIT)
        assert g['hardware']==_read(G.path('retained',0))['hardware']
        opening,_ = prior.audit.audit(g,deck,float('inf') if fresh else G.CAP)
        change,onset = compare(g,r,state)
        row = dict(id=deck['assessment'][i]['id'],score=g['returns'],source=_hash(path),
                   commands=sum(len(p['actions']) for p in g['points']),
                   points=len(g['points']),censored=g['points'][-1]['reason']=='cap',
                   frozen_change=change,onsets=onset)
        if fresh:
            assert r['source']==_hash(path) and not row['censored']
            row.update(replay=_hash(study.evidence(i)))
        else:
            old = _read(G.path('retained',i))
            assert prior.audit.audit(old,deck,G.CAP)[0]==opening
            row.update(old=old['returns'],change=prior.divergence(old,g))
        if not row['censored']:
            events = g['points'][-1]['events']
            last = max(e['step'] for e in events if e['kind']=='legal_return' and e['side']==-1)
            hit = any(e['kind']=='contact' and e['side']==1 and e['step']>=last for e in events)
            fault = next(e for e in events if e['kind']=='point')
            row.update(touch=hit,fault=fault['reason'])
        rows.append(row)
    scores = [x['score'] for x in rows]
    return dict(scores=scores,total=sum(scores),median=median(scores),zero=scores.count(0),
                commands=sum(x['commands'] for x in rows),points=sum(x['points'] for x in rows),
                frozen_changes=sum(x['frozen_change'] is not None for x in rows),games=rows)


def report():
    pilot, fresh = inspect(P), inspect(study)
    assert pilot['scores']==_read(study.PLAN)['pilot']
    return dict(script=_hash(Path(__file__)),witness=_hash(Path(replay.__file__)),protocol=_hash(study.PLAN),pilot=pilot,fresh=fresh,
                passed=fresh['median']>=3 and fresh['zero']<=1)


if __name__=='__main__':
    s = report()
    _write(SUMMARY,s)
    for name in ('pilot','fresh'):
        print(name,{k:v for k,v in s[name].items() if k!='games'})
