"""CL537. Evaluate table and early-encoder drop clocks with native events sealed from updates."""
from copy import deepcopy
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import encounter_clock as clock,face_center as practice,optic_departure as outcome
from . import wrist_exchange as wrist,visible_returns as base
from .face_center import cuts,worker,engine,digest

ROOT = Path('artifacts/cl537_encounter_clock')


def observe(window,active,frozen=None,cold=None):
    event = window['event']
    timing = {name:event[name] for name in ('still','moving')}
    if window['base'] is not None:
        timing['height'] = window['base']
    prob = {}
    for k,v in (('carry',active),('frozen',frozen),('cold',cold)):
        if v is not None:
            timing[k],prob[k] = v.read(event)
    when,turn = clock.label(window['samples'],event['axis'])
    target = when-window['t']
    for fit in (active,cold):
        if fit is not None:
            fit.observe(event,target,turn)
    return dict(t=window['t'],sample=window['stamp'],label=target,turned=turn,
                predicted=timing,brier={k:(v-turn)**2 for k,v in prob.items()})


def table(files,arm,shift,model,held):
    frozen,cold = (deepcopy(model),clock.Fit()) if held else (None,None)
    rows = []
    for path in ([cuts.live.ROOT/'online/live-0.json.gz'] if held else practice.SOURCES):
        files.add(path)
        if held:
            old = outcome.ROOT/'results.json'
            files.add(old)
            labels = {(v['launch'],v['leg']):'error' in v for v in worker._read(old)['rows']}
        for i,g in enumerate(worker._read(path)['games']):
            obs = [o for p in g['points'] for o in p['obs']]
            poses = arm.pose(np.asarray([o[2] for o in obs]))
            poses[:,:3] += shift
            for j,r in enumerate(g['requests']):
                t = r['tick']
                end = g['requests'][j+1]['tick'] if j+1<len(g['requests']) else len(obs)
                stream = ((k,obs[k][1],poses[k],poses[k],None) for k in range(t,end))
                window = next(clock.encounters(stream,1,0,0),None)
                row = dict(game=i,leg=j,won=j<g['returns'])
                if window is not None:
                    row.update(observe(window,model,frozen,cold))
                if held:
                    p, = g['points']
                    hit = p['placements']['delivered'][j]['near_contact']
                    row.update(contact=None if hit is None else hit['time']*60,
                               readable=labels[p['card']['id'],j])
                rows.append(row)
    return rows


def drop(files,arm,model,slot):
    path = wrist.ROOT/f'online-{slot}.json.gz'
    files.add(path)
    data = worker._read(path)['record']
    history = data['history']
    hands = arm.pose(wrist.sensor.encoder(np.array([o[1] for o in history])))
    height = base.Flight()
    def stream():
        for t in range(0,len(history),2):
            x = history[t][0]
            result = height.update(t-4,x,hands[0,2]+.026)
            remaining = None if result is None else float(result[0]-t)
            # Public encoder at t-1, preceding exposure bracketed by t-5 and t-3.
            aligned = (hands[max(t-5,0)]+hands[max(t-3,0)])/2
            yield t,x,hands[max(t-1,0)],aligned,remaining
    active,cold = deepcopy(model),clock.Fit()
    rows = [observe(w,active,model,cold) for w in clock.encounters(stream(),2,1,4)]
    events = [v['time']*60 for v in data['tape']['events'] if v['kind']=='contact']
    used = set()
    for row in rows:
        key = next((i for i,c in enumerate(events) if i not in used and row['sample']<=c<=row['sample']+clock.WINDOW),None)
        row.update(slot=slot,contact=None if key is None else events[key],index=key)
        if key is not None:
            used.add(key)
    return rows,len(events)


def summary(rows,total):
    timely = [r for r in rows if r['contact'] is not None and 't' in r and r['t']<r['contact']]
    visible = [r for r in rows if 't' in r]
    out = dict(n=len(rows),seen=len(visible),contacts=total,timely=len(timely),turns=sum(r['turned'] for r in visible))
    if visible:
        out['brier'] = {k:float(np.mean([r['brier'][k] for r in visible])) for k in visible[0]['brier']}
    for group,part in (('mae',timely),('paired',[r for r in timely if 'height' in r['predicted']])):
        if part:
            out[group] = {k:float(np.mean([abs(r['contact']-r['t']-r['predicted'][k]) for r in part]))
                for k in part[0]['predicted'] if all(k in r['predicted'] for r in part)}
            out[group+'_n'] = len(part)
    return out


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,engine.forecast.optics.gap.DATA}
    files.update(Path(k.__file__) for k in (clock,practice,cuts,worker,engine,body,wrist,wrist.sensor,base))
    arm = body.Arm()
    shift = engine.load_shift()
    start = process_time()
    model = clock.Fit()
    training = table(files,arm,shift,model,False)
    prior = deepcopy(model)
    tt = table(files,arm,shift,model,True)
    groups = {'table':summary(tt,sum(r['contact'] is not None for r in tt))}
    for status in (False,True):
        subset = [r for r in tt if r['readable']==status]
        groups['readable' if status else 'missing'] = summary(subset,sum(r['contact'] is not None for r in subset))
    drops = []
    total = 0
    for slot in (0,1,4,5):
        rows,n = drop(files,arm,prior,slot)
        groups[str(slot)] = summary(rows,n)
        drops.extend(rows)
        total += n
    groups['drop'] = summary(drops,total)
    groups['first'] = summary([r for r in drops if r['index']==0],4)
    for k,v in groups.items():
        print(k,v)
    def better(s):
        z = s['mae']
        return s['timely']>=.75*s['contacts'] and s['brier']['carry']<=s['brier']['cold'] and (
               z['carry']<=.9*min(z['still'],z['moving']))
    paired = groups['drop']['paired']
    passed = all(better(groups[k]) for k in ('table','drop')) and paired['carry']<paired['height']
    simple = paired['moving']<=.9*paired['height'] and all(
        sum(groups[str(i)]['paired']['moving']-groups[str(i)]['paired']['height'] for i in pair)<0
        for pair in ((0,1),(4,5)))
    print(prior.n,passed,simple)
    out = dict(train=[len(training),prior.n],groups=groups,table=tt,drops=drops,passed=passed,simple=simple,
         cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',out)


if __name__=='__main__':
    report()
