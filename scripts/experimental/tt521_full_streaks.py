"""Conditional fixed sixteen-streak assessment of separated-reference face feedback."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt516_tilt_trials as T
from . import tt521_transfer as transfer
from . import tt521_live_reference as live
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = transfer.development.ROOT / 'full-streaks'
PLAN = ROOT / 'protocol.json'
MATCH = T.C.servo.match
ROLES = ('stock', 'coupled', 'shadow')


def seal():
    if PLAN.exists():
        return check()
    r = transfer.report(transfer.check())
    if not r['fresh_full16_gate_passed']:
        raise ValueError('Complete natural transfer gate did not pass')
    original = _read(T.C.plan.PLAN)
    p = dict(schema='tt521_frozen_public_repeated_receive_full16_v1',
             seed=original['seed'], assessment=original['assessment'], shots=original['shots'],
             continuation_ids=original['continuation_ids'], roles=ROLES,
             pins={str(f): _hash(f) for f in (Path(__file__), Path(live.__file__),
                 Path(live.separated.__file__), Path(live.coupled.__file__), T.C.plan.PLAN,
                 transfer.PLAN, transfer.ROOT/'results.json', T.C.CORPUS)},
             core=1, niceness=6,
             controller='Unchanged TT503, coupled +.04, separate-reference +.04. No live model, '
                        'teacher, body-state prediction, library selection, reward gate or refit.',
             cue='At each first current public -0.89<y<-0.49, vy<-1.10 and original public phase age>0. '
                 'Re-arm only after observed outward vy>.7,y>-.20. Actual phase/temporal observations advance '
                 'exactly once per clock. Same trigger in both +.04 roles. No episode/release/native gate.',
             handoff='Original first observed outward vy>.7. Shadow synchronizes only internal nominal '
                     'reference to true reference before ordinary feedback. Real encoder/ref untouched.',
             score='All sixteen preassigned TT516 fresh starts for all three roles, complete uninterrupted '
                   'streaks across opponent losses/no feeds/lets to first lost playable point. Original native '
                   'timeouts remain incomplete/censored, never a fault. No performance-driven stop or extra starts.',
             parity='Known natural8657 complete point: ordinary versus repeated zero-dose reference controller '
                    'must match raw RGB, public observations, issued commands, events and placements bitwise. '
                    'Ordinary must also match archived physical tape. This is engineering, not performance.',
             limitation='Frozen primitive usage at every eligible receive, not a new adaptive readout. '
                        'Actual earned practice determined the primitive and architecture; full16 is transfer.')
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, p)
    return p


def check():
    p = _read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f)) != h:
            raise ValueError(f'TT521 full-streak pin changed: {f}')
    return p


def point(card, shot, role):
    actors = []
    cls = {'stock': live.coupled.stock.Player, 'coupled': live.Coupled,
           'shadow': live.Shadow, 'zero': live.Zero}[role]
    def build(*args, **kwargs):
        actor = cls('phased')
        actors.append(actor)
        return actor
    cam = T.M.WORLD[0][1][0]
    capture = cam.capture
    pixels = sha256()
    def read():
        pair = capture()
        for eye in ('left','right'):
            pixels.update(pair[eye].tobytes())
        return pair
    wall,cpu = monotonic(),process_time()
    with (patch.object(T.C.NEAR.source,'far',T.C.NEAR.local.partner),
          patch.object(T.M.C.core,'draw',T.C.plan.DRAW),
          patch.object(T.C.NEAR.local.court.actor,'Player',build),
          patch.object(cam,'capture',read)):
        got = T.C.NEAR.local.court.native(card,shot,'phased')
    if len(actors)!=1:
        raise ValueError('Unexpected direct actor count')
    actor = actors[0]
    return dict(card=card,shot=shot,record=got['record'],summary=got['summary'],
                rgb_sha256=pixels.hexdigest(),starts=getattr(actor,'starts',[]),
                modes=[] if role=='stock' else live.moves(actor),
                actor_cpu_s=actor.cpu,actor_calls=actor.calls,
                cpu_s=process_time()-cpu,wall_s=monotonic()-wall)


def parity():
    W = next(w for w in _read(T.C.CORPUS)['rows'] if w['key']=='stock/8657')
    b = point(W['card'],W['shot'],'stock')
    z = point(W['card'],W['shot'],'zero')
    fields = ('actions','events','placements','public_demonstration')
    if any(digest_json(b['record'][k])!=digest_json(z['record'][k]) for k in fields):
        raise ValueError('Repeated zero-dose controller changed complete physical point')
    if b['rgb_sha256']!=z['rgb_sha256']:
        raise ValueError('Repeated zero-dose controller changed raw RGB')
    if any(digest_json(b['record'][k])!=digest_json(W[k]) for k in ('actions','events','placements')):
        raise ValueError('Known ordinary complete native control changed')
    _write(ROOT/'disabled-parity.json.gz',dict(stock=b,zero=z,bitwise_fields=list(fields)+['raw_RGB'],
         archived_ordinary_exact=True,complete_native_points=2,new_performance_releases=0))
    print('TT521 complete disabled parity',len(b['record']['actions']),len(z['starts']),flush=True)


def play_stream(p, i, role):
    dest = ROOT/f'streak-{i:02d}-{role}.json.gz'
    d = _read(dest) if dest.exists() else dict(plan_sha256=_hash(PLAN),role=role,points=[],complete=False)
    if d['plan_sha256']!=_hash(PLAN):
        raise ValueError('Changed full-streak protocol')
    count = MATCH.verify_stream(d,p,i)
    while not d['complete']:
        n = len(d['points'])
        card,shot = MATCH.serve(p,i,n)
        got = point(card,shot,role)
        record = got['record']
        counter = MATCH.PointCounter(count)
        counter.observe(record['events'])
        terminal = counter.terminal
        if terminal is None or terminal['kind']=='timeout':
            _write(ROOT/f'censored-{i:02d}-{role}-{n}.json.gz',dict(point=got,opening_count=count,
                    reason='Original native unresolved timeout; not counted as a lost playable point'))
            d['censored']=True
            _write(dest,d)
            return
        score = counter.finish()
        q = dict(point_index=n,**got,**score,
                 actions=record['actions'],events=record['events'],placements=record['placements'])
        count = score['closing_count']
        d['points'].append(q)
        d.update(complete=score['reason']=='arm_fault',returns=count)
        MATCH.verify_stream(d,p,i)
        _write(dest,d)
        print('TT521 full',i,card['id'],role,n,score['reason'],count,
              'starts',len(got['starts']),'cpu',round(got['cpu_s'],3),flush=True)


def report(p):
    rows=[]
    for i,c in enumerate(p['assessment']):
        v={}
        for role in ROLES:
            f=ROOT/f'streak-{i:02d}-{role}.json.gz'
            if f.exists():
                d=_read(f);MATCH.verify_stream(d,p,i)
                v[role]=dict(returns=d.get('returns',0),complete=d['complete'],
                    censored=d.get('censored',False),points=len(d['points']),
                    cpu_s=sum(q['cpu_s'] for q in d['points']),wall_s=sum(q['wall_s'] for q in d['points']),
                    observed_mode_starts=sum(len(q['starts']) for q in d['points']))
        rows.append(dict(index=i,id=c['id'],width=c['exposure'],roles=v))
    stats={}
    for role in ROLES:
        x=[r['roles'][role]['returns'] for r in rows if role in r['roles'] and r['roles'][role]['complete']]
        stats[role]=dict(n_complete=len(x),total=sum(x),median=None if not x else float(np.median(x)),
                         zeros=x.count(0),scores=x)
    out=dict(protocol_sha256=_hash(PLAN),rows=rows,roles=stats,
             complete=all(q['n_complete']==16 for q in stats.values()))
    _write(ROOT/'results.json',out)
    return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']})
    os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    wall,cpu=monotonic(),process_time();T.C.worker((p['core'],))
    if not (ROOT/'disabled-parity.json.gz').exists():
        parity()
    for i in range(len(p['assessment'])):
        # Balance chronological host/order effects without choosing by score.
        order=ROLES[i%3:]+ROLES[:i%3]
        for role in order:
            play_stream(p,i,role)
            report(p)
    out=report(p)
    _write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=monotonic()-wall,
                                         complete=out['complete']))
    print('TT521 full final',out['roles'],flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'))
    args=a.parse_args()
    if args.stage=='seal':
        p=seal();print(_hash(PLAN),[c['id'] for c in p['assessment']])
    elif args.stage=='report':
        print(report(check()))
    else:
        native()
