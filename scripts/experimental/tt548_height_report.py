"""Recount the score-trained motor height bias and compare complete ordinary streaks."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt548_aim_height as study
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes
from .tt462_streak_witness import native_stats,update_count


def same_incoming(a,b):
    return study.court.V.T.origin.arrival(a['events'],a['placements']['delivered'][0]) == study.court.V.T.origin.arrival(
        b['events'],b['placements']['delivered'][0])


def sentinel(core):
    study.seal()
    study.court.C.worker([core])
    path=study.HELD.parent/'streak-00-stock.json.gz'
    replay=study.stream(_read(study.HELD),0,'sentinel',study.Credit(),0)
    old=_read(path)
    def hashes(tape):
        return [{k:digest_json(p[k]) for k in ('actions','events','placements')} for p in tape['points']]
    if hashes(old)!=hashes(replay):
        raise ValueError('Inactive calibration changed the original arm')
    _write(study.ROOT/'stock-parity.json',dict(archive_sha256=_hash(path),hashes=hashes(replay),
        controls=sum(len(p['actions']) for p in replay['points']),returns=replay['returns']))


def prior_contact():
    files = sorted(Path('artifacts/tt537_dense_streaks').glob('streak-*-stock.json.gz')) + sorted(
        Path('artifacts/tt503_factored_servo/retention').glob('streak-*-phased.json.gz'))
    hits={}
    if len(files)!=48:raise ValueError('Expected the original two 24-streak diagnostic cohorts')
    for f in files:
        for p in _read(f)['points']:
            for z in p['placements']['delivered']:
                c=z['near_contact']
                if c:
                    label='legal' if z['near_landed'] else p['terminal']['reason']
                    hits.setdefault(label,[]).append(1000*(c['location'][2]-c['racket'][2]))
    return {k:dict(n=len(v),median_mm=float(np.median(v)),p10_p90_mm=np.quantile(v,[.1,.9]).tolist()) for k,v in hits.items()}


def evaluate(files):
    scores=[];powered=missed=0;opening=[]
    for f in files:
        row=_read(f)
        if not row['complete']:raise ValueError('Incomplete match')
        count=0
        for p in row['points']:
            stats=native_stats(p['events']);v=update_count(count,stats);count=v['closing']
            if count!=p['closing_count'] or v['reason']!=p['reason']:raise ValueError('Independent referee disagrees')
            powered+=stats['answered'];missed+=stats['near']-stats['answered']
        if count!=row['returns']:raise ValueError('Incorrect win carry')
        first=next(p for p in row['points'] if p['offers'])
        opening.append(rally_outcomes(first['events'])[0]['legal'])
        scores.append(count)
    return dict(scores=scores,opening=opening,total=sum(scores),median=float(np.median(scores)),zero=scores.count(0),
                answered=powered,opponent_missed=missed,best=max(scores),ge5=sum(v>=5 for v in scores))


def report():
    plan=study.seal();model=_read(study.ROOT/'checkpoint.json')
    train=[_read(study.ROOT/f'practice-{i:02d}.json.gz') for i in range(plan['practice_count'])]
    completed=study.Credit()
    nr=Counter();leg=Counter();subsequent=Counter();rew=Counter();clocks=Counter();missing=0
    for tape in train:
        for p in tape['points']:
            if p['prior']!=completed.state():raise ValueError('Prior differs from actual chronological prefix')
            for z in p['windows']:
                if z['reward'] is None:
                    missing+=1;continue
                k=z['choice'];nr[k]+=1;leg[k]+=int(z['reward']);clocks[k]+=z['query_clocks']
                if z['next_legal'] is not None:
                    subsequent[k]+=1;rew[k]+=int(z['next_legal'])
            completed.settle(p['windows'])
            if p['after']!=completed.state():raise ValueError('Wrong chronological update')
    if any(model[k]!=v for k,v in completed.state().items()):raise ValueError('Checkpoint mismatch')
    out=dict(protocol=_hash(study.PLAN),checkpoint=_hash(study.ROOT/'checkpoint.json'),
        prior_native_diagnostic=prior_contact(),practice_scores=[z['returns'] for z in train],
        uncredited=missing,actions=[dict(offset_m=float(offset),assigned=nr[k],legal=leg[k],next_offered=subsequent[k],
            next_legal=rew[k],changed_lookup_clocks=clocks[k]) for k,offset in enumerate(study.OFFSETS)])
    if model['admitted']:
        files={r:[(study.HELD.parent/f'streak-{i:02d}-stock.json.gz' if r=='stock' else study.ROOT/f'{r}-{i:02d}.json.gz')
                for i in range(plan['test_count'])] for r in ('stock','learned','opposite')}
        arms={r:evaluate(fs) for r,fs in files.items()};out['held']=arms
        deltas={}
        for role in ('learned','opposite'):
            dif=np.subtract(arms[role]['scores'],arms['stock']['scores'])
            pay=list(zip(arms['stock']['opening'],arms[role]['opening']))
            for a,b in zip(files['stock'],files[role],strict=True):
                p,q=[next(v for v in _read(f)['points'] if v['offers']) for f in (a,b)]
                if p['card']!=q['card'] or not same_incoming(p,q):raise ValueError('Different opening opponent ball')
            deltas[role]=dict(longer=int(sum(dif>0)),shorter=int(sum(dif<0)),same=int(sum(dif==0)),
                same_physical_opening_rescue=pay.count((False,True)),same_physical_opening_loss=pay.count((True,False)),
                width_medians=[float(np.median(arms[role]['scores'][i::2])) for i in (0,1)])
        out['paired']=deltas
    _write(study.ROOT/'results.json',out)
    print(out['actions'],out.get('paired'),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('sentinel','report'))
    parser.add_argument('--core',type=int,default=3)
    args=parser.parse_args()
    if args.stage=='sentinel':sentinel(args.core)
    else:report()
