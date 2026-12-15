"""CL174. Select complete trajectories in causal order using a single wrist frame."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import camera_games as job,camera_recall_score as learner,live_impulse_score as audit
from .camera_games import ROOT,OFFSETS,live,prior,_read,digest
from .live_score import _write,first

ROLES = (*learner.ROLES,'zero','locked')
SCENES = dict(ab=[1,2,1,2],ba=[2,1,2,1],nominal=[0]*4,ab0=[1,2,1,0],ba0=[2,1,2,0])


def catalog(files):
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body,tt462_streak_match as match
    arm = body.Arm()
    limits_file = live.base.deck.live_wing.w.m.cap.DATA
    files.update([body.MODEL,F.BANK,limits_file,live.sensor.entry.DATA,prior.drop.reader.gap.DATA])
    files.update(Path(o.__file__) for o in (body,match,F,live,prior.drop.reader,prior.drop.reader.gap,
                prior.drop.impulse_roll))
    with np.load(F.BANK) as f,np.load(limits_file) as l,np.load(live.sensor.entry.DATA) as v:
        bank,limits,shift = dict(f),l['limits'],v['shift']
    with np.load(prior.drop.reader.gap.DATA) as f:
        np.testing.assert_array_equal(shift,f['shift'])
    model = prior.drop.prior.train(files)[0]['carry']
    origin = live.folder(0,'carry')/'grip-00.npz'
    with np.load(origin) as f:
        anchor = learner.mask(f['rgb'])
    records,photos,inputs,refs = {},{},{},{}
    cpu = commands = 0
    with job.context(),job.setup():
        for slot in range(4):
            geometry = []
            for name,offset in OFFSETS.items():
                path = live.folder(slot,name)
                plan,meta,geo = [path/k for k in ('protocol.json','fixed.json','geometry.json')]
                files.update((plan,meta,geo))
                p,r = _read(plan),_read(meta)
                assert p==job.protocol(slot,name) and all(digest(k)==h for k,h in p['pins'].items())
                assert r['protocol']==digest(plan) and len(r['files'])==4
                geometry.append(_read(geo))
                cpu += r['cpu']
                for i,sig in enumerate(r['files']):
                    key = (slot,i)
                    f = path/f'fixed-{i:02}.json.gz'
                    photo,nominal = path/f'views-{i:02}.npz',path/f'grip-{i:02}.npz'
                    files.update([f,photo,nominal])
                    assert digest(f)==sig
                    g = _read(f)
                    assert g['protocol']==r['protocol'] and g['start']==g['end']==p['start'] and g['complete']
                    assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
                    commands += audit.replay(arm,shift,'zero',g,offset,F,bank,limits)['commands']
                    assert digest(nominal)==g['impulse']['grip']
                    with np.load(photo) as pix,np.load(nominal) as neutral:
                        rgb = pix['rgb']
                        np.testing.assert_array_equal(rgb[0],neutral['rgb'])
                    if name=='zero':
                        photos[key],refs[key] = rgb,g
                        inputs[key] = [learner.decoded(frame,model) for frame in rgb]
                    else:
                        np.testing.assert_array_equal(photos[key],rgb)
                        audit.audit.compare(refs[key],g)
                    pt = first(g)
                    w = pt['windows'][0]
                    y = prior.drop.amounts(arm,shift,w['ticks'],w['t'],w.get('outgoing',[]))[1]
                    outcomes = [p['reason'] for p in g['points']]
                    assert outcomes.count('arm_fault')==1 and g['returns']>=outcomes.count('opponent_miss')
                    assert g['returns']==sum(c['legal'] for *_,c in audit.packets(g))
                    records[key,name] = dict(launch=pt['card']['id'],legal=pt['credit'][0]['legal'],reading=y,
                             total=g['returns'],misses=outcomes.count('opponent_miss'))
            assert all(g==geometry[0] for g in geometry)
    assert len(set(v['launch'] for v in records.values()))==16
    return inputs,anchor,records,cpu,commands


def schedule(poses):
    return [((slot,i),view) for i,view in enumerate(poses)
            for slot in ((0,1,2,3) if i%2==0 else (2,3,0,1))]


def select(memory,role,x):
    val = memory.predict(**x) if role!='zero' else 0.
    return min(OFFSETS,key=lambda k:(abs(val-OFFSETS[k]),abs(OFFSETS[k]))),val


def play(role,order,inputs,anchor,records,exclude=None):
    m = learner.Memory('context' if role=='locked' else role,anchor)
    history = []
    for i,(key,view) in enumerate(order):
        x = inputs[key][view]
        name,estimate = select(m,role,x)
        event = records[key,name]
        row = dict(**event,move=name,estimate=estimate)
        if key[0]!=exclude and role!='zero' and (role!='locked' or i<8):
            m.observe(**x,reading=event['reading'],legal=event['legal'])
        history.append(row)
    return summarize(history,len(m.keys))


def probes(history,order,inputs,anchor,records):
    # Read counterfactual trajectories only after the action sequence is fixed.
    m = learner.Memory('context',anchor)
    for i,((key,view),event) in enumerate(zip(order[:-1],history[:-1],strict=True)):
        x = inputs[key][view]
        assert select(m,'context',x)[0]==event['move']
        next_key,j = order[i+1]
        assert next_key[0]!=key[0]
        future = inputs[next_key][j]
        before = select(m,'context',future)[0]
        m.observe(**x,reading=event['reading'],legal=event['legal'])
        after = select(m,'context',future)[0]
        assert after==history[i+1]['move']
        event['probe'] = dict(change=before!=after,before=before,after=after,
            net=int(records[next_key,after]['legal'])-int(records[next_key,before]['legal']))


def summarize(history,keys):
    totals = [z['total'] for z in history]
    wins = [int(z['legal']) for z in history]
    assert sum(wins)+totals.count(0)==16
    return dict(history=history,total=sum(totals),median=float(np.median(totals)),zeros=totals.count(0),
                openings=sum(wins),replies=sum(totals)-sum(z['misses'] for z in history),
                blocks=np.reshape(wins,(4,4)).sum(1).tolist(),seen=sum(v['reading'] is not None for v in history),
                first=[z['legal'] for z in history[::4]],contexts=keys)


def contrast(player,control):
    a,b = player['history'],control['history']
    assert [v['launch'] for v in a]==[v['launch'] for v in b]
    delta = [int(x['legal'])-int(y['legal']) for x,y in zip(a,b,strict=True)]
    return dict(gained=delta.count(1),lost=delta.count(-1),net=sum(delta),later=sum(delta[8:]),
                last_losses=delta[12:].count(-1),extra=player['total']-control['total'])


def holdout(order,inputs,anchor,records):
    out = {}
    for role in ('context','global_last','frozen','local_last'):
        by_tool = [play(role,order,inputs,anchor,records,i)['history'] for i in range(4)]
        out[role] = summarize([by_tool[key[0]][i] for i,(key,_) in enumerate(order)],None)
    return dict(stats=out,paired={k:contrast(out['context'],v) for k,v in out.items() if k!='context'})


def report():
    sys.setrecursionlimit(5000)
    files = {Path(o.__file__) for o in (job,prior,learner,audit,audit.audit,prior.drop,prior.drop.prior)}
    files.update([Path(__file__),ROOT/'PROTOCOL.md',ROOT/'HOLDOUT.md',prior.ROOT/'results.json'])
    data,anchor,records,cpu,commands = catalog(files)
    start = process_time()
    results = {}
    for name,poses in SCENES.items():
        order = schedule(poses)
        stats = {k:play(k,order,data,anchor,records) for k in ROLES}
        probes(stats['context']['history'],order,data,anchor,records)
        paired = {k:contrast(stats['context'],v) for k,v in stats.items() if k!='context'}
        frozen,last = paired['frozen'],paired['global_last']
        passed = frozen['net']>=2 and last['net']>=1 and last['later']>=1 and min(last['extra'],frozen['extra'])>=0
        results[name] = dict(stats=stats,paired=paired,passed=passed)
        if name in ('ab','ba'):
            results[name]['holdout'] = holdout(order,data,anchor,records)
    passed = all(results[k]['passed'] and results[k+'0']['paired']['frozen']['last_losses']==0 for k in ('ab','ba'))
    return dict(groups=results,advance=passed,commands=commands,cpu=cpu,selection_cpu=process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['cpu'],r['commands'])
    for name,group in r['groups'].items():
        print(name,group['passed'],{k:[v['openings'],v['total']] for k,v in group['stats'].items()})
