"""CL718. Replay motor receipts and the simulated impact path from saved observations."""
from hashlib import sha256
import json
import numpy as np
from . import exposure_play as play, flexible_desk as desk

ROOT = play.ROOT


def active(hit):
    return hit['speed']>.05 and hit['rise']>=.045


def check(row, step, *, authorization="allowed", frequency=1.):
    role = row['role']
    rig, _ = play.rig_for(row['mode'],row['flex'])
    world = desk.World(rig,row['seed'],'drop')
    world.flex.omega *= frequency
    trace = row['trace']
    assert [r['i'] for r in trace]==list(range(-15,46))
    detections = iter(row['detections'])
    old = np.zeros(5)
    started = False
    for r in trace:
        i = r['i']
        for sample in r['obs']['samples']:
            frame = next(detections)
            note = frame['gate']
            assert note['read']==i/30. and note['stamp']+.009<=note['read']
            if sample:
                assert sample['t']==note['stamp']+.5
            if note[authorization] and not started:
                assert note['clearance']>.1 and note['evidence'] and note['read']>=0.
                started = True
        assert started==r['obs']['allowed']
        result = step(role if i==-15 else None,r['obs'])
        world.advance(i,result.pop('steps'))
        assert all(r[k]==v for k,v in result.items())
        cmd = np.array(result['issued'])
        assert abs(cmd).max()<=3 and abs(cmd-old).max()<=360*8/4096+1.e-9
        if not result['started'] or result['stopped'] or role=='hold':
            assert np.array_equal(cmd,old)
        old = cmd
    assert next(detections,None) is None
    assert world.hits==row['contacts'] and world.end==row['end']


def evaluate(row):
    trace, hits = row['trace'], row['contacts']
    q,u = (np.array([r[k] for r in trace]) for k in ('measured','issued'))
    times = np.arange(len(trace))/30
    def first(test):
        return next((r['i']/30 for r in trace if test(r)), None)
    def metrics(data):
        return desk.quality.score(times,data,desk.quality.AXES)['arm']
    holds = list(desk.quality.holds(times,u,q,desk.quality.AXES))
    def timing(hit):
        r = next((a for a in reversed(trace) if a['i']/30<hit['time'] and a['estimate'] is not None),None)
        return None if r is None else 1000*(r['estimate']-.5-hit['time'])
    flag = [active(h) for h in hits]
    return dict(seed=row['seed'], flex=row['flex'], role=row['role'], mode=row['mode'],
                gate=first(lambda r:r['started']),write=first(lambda r:any(r['issued'])),
                motion=first(lambda r:max(map(abs,r['measured']))>=.17),
                stopped=first(lambda r:r['stopped']), end=row['end'],
                ready=bool(abs(q[-5:]).max()<.35), active=flag,
                predictions_ms=[timing(h) for h in hits[:3]],
                contacts=[[1000*h['speed'],1000*h['rise'],1000*h['radius'],h['time']] for h in hits],
                holds=len(holds), repeated=sum(h['reversals']>=2 for h in holds),
                late_deg=sum((h['late_deg'] or 0) for h in holds),
                target=metrics(u),actual=metrics(q))


def summarize(data):
    def median(v):
        eligible = [x for x in v if x is not None]
        return float(np.median(eligible)) if eligible else None
    def value(r,j,k):
        return r['contacts'][j][k] if len(r['contacts'])>j else None
    def counts(j):
        return sum(bool(r['active'][j:j+1] and r['active'][j]) for r in data)
    return dict(n=len(data),active=[counts(j) for j in range(4)],
                pair=sum(r['active'][1:3]==[True,True] for r in data),
                all_active=sum(sum(r['active']) for r in data),
                best=max(max([len(s) for s in ''.join('x' if v else ' ' for v in r['active']).split()]+[0]) for r in data),
                misses=sum(r['gate'] is None for r in data),
                early=sum(r['write'] is not None and r['write']<0 for r in data),
                writes=sum(r['write'] is not None for r in data),
                expired=sum(r['stopped'] is not None for r in data),near_end=sum(r['ready'] for r in data),
                med_ms={k:median([1000*r[k] if r[k] is not None else None for r in data]) for k in ('gate','write','motion')},
                speed=[[value(r,j,0) for r in data] for j in range(3)],
                rise_mm=[median([value(r,j,1) for r in data]) for j in range(3)],
                time_error_ms=median([r['predictions_ms'][1] for r in data if len(r['predictions_ms'])>1]),
                holds=sum(r['holds'] for r in data),repeated=sum(r['repeated'] for r in data),
                late_deg=sum(r['late_deg'] for r in data),
                motion={k:{j:median([r[k][j] for r in data]) for j in ('reversals','speed','jerk_per_speed','concurrent')}
                        for k in ('actual','target')})


def main():
    paths = [ROOT/f'case-{i}.json.gz' for i in range(6)]
    results = []
    with play.engine() as step:
        for index,path in enumerate(paths):
            group = play.read(path)
            assert [(row['flex'],row['role']) for row in group]==[(b,k) for b in (False,True) for k in play.ROLES]
            for r in group:
                assert r['seed']==71801+index and r['mode']==('moved' if index%2 else 'fast')
                check(r,step)
                results.append(evaluate(r))
                control = group[len(play.ROLES) if r['flex'] else 0]
                for x,y in zip(control['trace'],r['trace'],strict=True):
                    assert x['obs']==y['obs'] and x['measured']==y['measured']
                    if x['issued']!=y['issued']:
                        break
    summary = {}
    for name, body in (('rigid',False),('flex',True),('all',None)):
        summary[name]={k:summarize([r for r in results if r['role']==k and (body is None or r['flex']==body)])
                       for k in play.ROLES}
        for k,s in summary[name].items():
            print(name,k,s['active'],'pair',s['pair'],'total',s['all_active'],'miss',s['misses'],
                  'second',[None if a is None else round(a,2) for a in s['speed'][1]])
    def seconds(role):
        return np.array([bool(r['active'][1:2] and r['active'][1]) for r in results if r['role']==role],int)
    effect = {}
    for k in play.ROLES[1:]:
        gain = seconds('clock')-seconds(k)
        effect[k]=dict(wins=int(sum(gain>0)),losses=int(sum(gain<0)),total=int(sum(gain)),
                       without_best=int(sum(gain)-max(gain.reshape(-1,2).sum(axis=1))))
    retain = (effect['regular']['total']>=2 and effect['regular']['without_best']>0
              and all(summary[k]['clock']['active'][1]>=3 for k in ('rigid','flex'))
              and summary['all']['clock']['early']==0)
    print('replicate',retain,effect)
    out = dict(summary=summary,effect=effect,replicate=retain,trials=results,
               hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in paths})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
