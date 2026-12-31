"""CL2091. Explain the readout with coverage, time left to strike, and delivery."""
import json
from pathlib import Path
import numpy as np
from . import rally_action91_report as score
from .rally_action91_report import first,trial,later,ROOT,review,key,grade

EFFECTS = ROOT/'effects.json'


def row(r,role,bank,limit):
    value = r['values'][role]
    g = grade(r,role)
    q = np.array(value['q'])
    _,a,side,code = value['reads'][-1]
    z = np.array(code)
    x = np.array(a)
    dt = 60.*x[2]+z[10]
    t = dt + 4.
    branch = int(abs(q[0,0])>.39 and q[0,2]>-.82)
    support = bank[branch]
    d = np.linalg.norm((support.keys-x)/first.player.WIDTH,axis=1)
    neighbors = np.argpartition(d,20)[:20]
    target,rate = z[:5],z[5:10]
    def ratio(reserve):
        need = target-rate*reserve-q[4]
        cap = np.where(need>0.,limit[1],limit[0])
        return abs(need)/np.maximum(1.,dt-reserve)/cap
    point = g['approach'][0]
    hit = point is not None and g['hit']
    end = (round(point*480.)-1)//8 if hit else round(t)
    k = int(np.clip(end,1,min(45,len(q)-1)))
    err = q[k]-(target+(k-t)*rate)
    vel = q[k]-q[k-1]-rate
    state = ('retain' if g['win'] else 'lose') if r['sample']['won'] else (
        'rescue' if g['win'] else 'miss')
    return dict(key=key(r),role=role,state=state,hit=hit,overlap=value['clearance']['negative'],
                inputs=x, clock=t, actual=point*60. if hit else None, available=dt,
                need=ratio(0.), turn=ratio(3.), cost=np.median(support.cost[neighbors]),
                distance=min(d),lag=err,rate_error=vel,exit_y=g['exit'][3] if hit else None,
                radius=g['exit'][8] if hit else None)


def group(records):
    def stat(part):
        return dict(n=len(part),over=sum(max(x['need'])>1. for x in part),
                over_turn=sum(max(x['turn'])>1. for x in part),
                mean_lag=np.mean([np.linalg.norm(x['lag']) for x in part]),
                mean_rate_error=np.mean([np.linalg.norm(x['rate_error']) for x in part]),
                median_cost=np.median([x['cost'] for x in part]),
                median_distance=np.median([x['distance'] for x in part]))
    return {state:stat([x for x in records if x['state']==state]) for state in
            sorted(set(x['state'] for x in records))}


def stopped(rows,name):
    # Compare all measured axes on simultaneous quiet commands after the hit.
    # Report both per-joint movement and movement once the entire arm stops.
    n = whole = 0
    movement, drift = np.zeros(5),np.zeros(5)
    for r in rows:
        value = r['values'][name]
        g = grade(r,name)
        if not g['hit'] or g['approach'][0] is None:
            continue
        start = int(np.ceil(g['approach'][0]*60.))
        end = min(len(value['q'])-1,46)
        if end<=start:
            continue
        step = abs(np.diff(value['q'][start:end+1],axis=0))
        near = abs(np.array(value['tape'][start:end]))<.001
        n += int(near.sum())
        movement += (near*step).sum(0)
        mask = np.all(near,axis=1)
        whole += int(mask.sum())
        drift += step[mask].sum(0)
    return dict(quiet_axis_ticks=n,travel=movement,whole_ticks=whole,drift=drift,
                per_quiet_axis=movement.sum()/max(n,1),per_whole_tick=drift.sum()/max(whole,1))


def main():
    files = {Path(__file__),ROOT/'DIAGNOSTIC.md',first.DEVELOP,later.OUTPUT,first.train.BANK,
             Path(score.__file__),Path(first.player.__file__),review.AUDIT}
    cap = np.array(json.loads(review.AUDIT.read_bytes())['cap'])
    with np.load(first.train.BANK) as fit:
        bank = [first.player.Map(*(fit[k+i] for k in 'kzc')) for i in ('0','1')]
    records = []
    for source,names in [(first.DEVELOP,['late']),(later.OUTPUT,later.ACTORS)]:
        rows = first.history.read(source)['rows']
        for r in rows:
            if r['sample']['branch']=='wide':
                records.extend(row(r,k,bank,cap) for k in names)
    groups = {k:group([r for r in records if r['role']==k]) for k in ('late',*later.ACTORS)}
    print('carry',groups['carry'])
    for rec in records:
        if rec['state']=='lose' or rec['overlap']:
            print(rec['key'],rec['role'],rec['state'],rec['overlap'],rec['distance'],rec['cost'],
                  rec['inputs'][:6],rec['lag'],rec['need'],rec['turn'],rec['exit_y'])
    quiet = {name:stopped(rows,name) for name in rows[0]['values']}
    trial.save(EFFECTS,files,groups=groups,rows=records,after_contact=quiet)


if __name__=='__main__':
    main()
