"""CL1637. Audit forecast activity, receipt timing, actuator motion and score."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import waiting_flight_replay as repeat, camera_brake_score as stop
from .camera_brake_score import grade, audit, ref
from .waiting_flight import MODES, ROOT, active, fit, job, path

PLAYERS = ('base',*MODES)


def timing(row,mode):
    saved = []
    seen = set()
    waiting = mode!='base'
    prior = False
    permission = start = choice = write = None
    move = 0.
    for t in row['trace']:
        obs = t['obs']
        allow = obs['allowed']
        if allow and permission is None:
            permission = t['i']
        if waiting:
            info = t['waiting']
            assert info['allowed']==bool(prior and allow)
            windows = iter(info['windows'])
            for p in obs['samples']:
                if p is None:
                    continue
                assert p['t']<=obs['now']+.5+1.e-8
                if saved and (p['t']-saved[-1]['t']>.085 or p['vz']-saved[-1]['vz']>.65):
                    saved = []
                saved = [*saved[-5:],p]
                if info['allowed']:
                    seen.add(p['t'])
                stamps = [q['t'] for q in saved if mode!='cold' or q['t'] in seen]
                w = next(windows)
                assert stamps==w['stamps'] and (len(stamps)>=3 or w['time'] is None)
            assert next(windows,None) is None
        assert t['started']==bool(allow and (not waiting or prior))
        prior = allow
        if t['started'] and start is None:
            start = t['i']
        if t['choice'] and choice is None:
            choice = t['i']
        if t['issued']!=row['prefix']['origin']:
            if write is None:
                write = t['i']
            assert start is not None
            if choice is None:
                move = max(move,float(np.max(abs(np.subtract(t['issued'],row['prefix']['origin'])))))
    assert permission is None and start is None or start==permission+int(waiting)
    first = row['contacts'][0]['time'] if row['contacts'] else None
    return dict(permission=permission,start=start,choice=choice,first_write=write,
                wait=None if choice is None else choice-start,early_movement=move,
                lead_ms=None if first is None or choice is None else 1000*(first-choice/30))


def measure(r,mode,common,settling):
    info = timing(r,mode)
    z = stop.old.grade(r)
    assert not z['invalid'] and not z['post_expiry']
    u = np.array([t['issued'][1:4] for t in r['trace']])/audit.STEP
    o = np.array(r['prefix']['origin'][1:4])/audit.STEP
    v = np.diff(u,axis=0,prepend=o[None])
    assert abs(v).max()<=8 and max(abs(u-o).max(),abs(u).max())<=34
    acc = np.diff(v,axis=0,prepend=np.zeros((1,3)))
    excess = []
    for i in audit.interval(r):
        c = r['trace'][i]['choice']
        limit = 4 if c and c['period'] is not None else 7
        if abs(acc[i]).max()>limit:
            excess.append([i,acc[i].tolist()])
    return dict(z,motion=audit.movement(r,common),end=settling,timing=info,excess=excess)


def block(g):
    files = [Path(__file__),Path(repeat.__file__),Path(stop.__file__),Path(grade.__file__),
             Path(audit.__file__),Path(ref.__file__),Path(stop.old.__file__),Path(stop.timing.__file__)]
    rows,receipts,_ = ref.source(g,'mixed','base',files)
    batch = {'base':rows}
    proof = {'base':ref.verify(g,'mixed','base',rows,receipts)}
    with active.config('mixed') as clock,job.condition(g,clock,'instant',[]) as src:
        mechanics = src.play.job.run.alternate(g)
    cost = 0.
    for mode in MODES:
        f = ROOT/f'cost-{mode}-{g}.json'
        data = json.loads(f.read_bytes())
        cost += data['cpu']
        files.extend((path(g,mode),f))
        assert fit.src.pins([Path(k) for k in data['pins']])==data['pins']
        batch[mode] = other = repeat.load(g,mode)
        for row,packet in zip(other,data['receipts'],strict=True):
            stop.timing.verify(row,packet,clock)
        proof[mode] = dict(reissued=repeat.replay(other,g,mode),
                           actuator=audit.receipts(other,mechanics))
    settle = {k:stop.settle(seq,mechanics) for k,seq in batch.items()}
    checks = []
    for i,row in enumerate(rows):
        cases = {k:seq[i] for k,seq in batch.items()}
        common = set.intersection(*(audit.interval(r) for r in cases.values()))
        check = dict(seed=row['seed'],level=row['level'],offer=row['offer'],group=g,common=len(common))
        for mode,r in cases.items():
            assert all(r[k]==row[k] for k in ('seed','offer','level','angle','release_z','sign'))
            if not i:
                assert all(r[k]==row[k] for k in ('local_body','warm','idle','prefix','cue'))
                for x,y in zip(r['trace'],row['trace'],strict=True):
                    assert x['obs']==y['obs'] and x['measured']==y['measured']
                    if x['issued']!=y['issued']:
                        break
            check[mode] = measure(r,mode,common,settle[mode][i])
        checks.append(check)
    with (ROOT/f'check-{g}.json').open('x') as out:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+job.base.cpu(),pins=fit.src.pins(files)),out,allow_nan=False)
        out.write('\n')


def summary(rows,mode):
    s = stop.summarize(rows,mode)
    play = [r for r in rows if r['level'] is not None]
    times = [r[mode]['timing'] for r in play if r[mode]['active']]
    lead = [v['lead_ms'] for v in times if v['lead_ms'] is not None]
    return dict(s,by_room=[sum(r[mode]['hits'] for r in play if r['group']==g) for g in range(4)],
                waits=[t['wait'] for t in times],pre_choice_movement=sum(t['early_movement']>0 for t in times),
                max_early_deg=max(t['early_movement'] for t in times),before=sum(x>0 for x in lead),
                lead=float(np.median(lead)) if lead else None,excess=sum(len(r[mode]['excess']) for r in play),
                gains=[r['seed'] for r in play if r[mode]['hits']>r['base']['hits']],
                losses=[r['seed'] for r in play if r[mode]['hits']<r['base']['hits']])


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:summary(rows,k) for k in PLAYERS}
    with (ROOT/'results.json').open('x') as out:
        json.dump(dict(stats=stats,cpu=sum(d['cpu'] for d in data)+job.base.cpu(),
                       pins=fit.src.pins([*files,Path(__file__)])),out,allow_nan=False)
        out.write('\n')
    print(stats)


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
