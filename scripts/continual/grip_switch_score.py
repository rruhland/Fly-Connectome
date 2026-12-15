"""CL088. Select complete trajectories causally from a verified action catalog."""
from pathlib import Path
import sys
import numpy as np
from . import grip_switch as job,live_impulse_score as s,paired_grip_score as vision
from .grip_switch import ROOT,PLAN,_read,_write,digest

ORDER = [(a,i) for i in range(4) for a in range(4)]
BLOCK = sorted(ORDER)
ROLES = ('cold','reset','zero','last','warm','frozen','pixels','both','wins','faults')
BY_VALUE = {v:k for k,v in job.FIXED.items()}


def key(rgb,pixels=False):
    mask = vision.v.cap.red(rgb)
    angular = vision.describe(mask)[0]
    if not np.isfinite(angular):
        return None
    return float(np.log(mask.sum()) if pixels else angular)


def lookup(memory,x):
    if x is None or not memory:
        return None
    z,value = min(reversed(memory),key=lambda pair:abs(x-pair[0]))
    return value if abs(x-z)<=.04 else None


def choose(role,memory,x):
    if role in ('reset','zero'):
        return role
    y = memory[-1][1] if role=='last' and memory else lookup(memory,x)
    if y is not None:
        return BY_VALUE[y]
    return 'zero' if role in ('both','wins','faults','frozen') else 'reset'


def evidence(g,role):
    paid = [c['legal'] for *_,c in s.packets(g)]
    for n,_,r in g['impulse']['updates']:
        if not r['estimate']:
            continue
        if (role=='wins' and not paid[n]) or (role=='faults' and paid[n]):
            continue
        return dict(shot=n,legal=paid[n],value=.12 if r['estimate']>0 else -.12)
    return None


def frame(path,i,g):
    f = path/f'grip-{i:02}.npz'
    assert g['impulse']['grip']==digest(f)
    with np.load(f) as data:
        return data['rgb']


def earlier():
    assert s.report()==_read(s.ROOT/'results.json')
    memory = []
    for a,i in BLOCK:
        path = job.live.folder(a,'carry')
        g = _read(path/f'fixed-{i:02}.json.gz')
        z = key(frame(path,i,g))
        r = evidence(g,'warm')
        if z is not None and r:
            memory.append((z,r['value']))
    return memory


def catalog(files):
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body,tt462_streak_match as match
    arm = body.Arm()
    with np.load(F.BANK) as f,np.load(s.base.deck.live_wing.w.m.cap.DATA) as l,np.load(s.sensor.entry.DATA) as v:
        bank,limits,shift = dict(f),l['limits'],v['shift']
    traces,frames,commands,cpu = {},{},0,0.
    for a in range(4):
        geometry = []
        for name in job.ROLES:
            path = job.folder(a,name)
            plan,meta,geo = [path/f for f in ('protocol.json','fixed.json','geometry.json')]
            files.update((plan,meta,geo))
            p,r = _read(plan),_read(meta)
            with job.context():
                assert p==job.protocol(a,name)
            assert all(digest(k)==h for k,h in p['pins'].items())
            assert r['protocol']==digest(plan) and len(r['files'])==4
            geometry.append(_read(geo))
            cpu += r['cpu']
            for i,sig in enumerate(r['files']):
                f = path/f'fixed-{i:02}.json.gz'
                assert digest(f)==sig
                g = _read(f)
                assert g['protocol']==r['protocol'] and g['start']==g['end']==p['start'] and g['complete']
                assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
                role = 'reset' if name=='reset' else 'zero'
                check = s.replay(arm,shift,role,g,job.FIXED.get(name,0.),F,bank,limits)
                commands += check['commands']
                rgb = frame(path,i,g)
                if (a,i) in frames:
                    np.testing.assert_array_equal(rgb,frames[a,i])
                    s.audit.compare(traces[a,i,'zero'],g)
                else:
                    frames[a,i] = rgb
                traces[a,i,name] = g
        assert geometry[0]==geometry[1]==geometry[2]==geometry[3]
    return traces,frames,commands,cpu


def play(order,role,traces,frames,prior):
    memory = list(prior) if role in ('warm','frozen') else []
    history,selected = [],{}
    for a,i in order:
        z = key(frames[a,i],role=='pixels')
        name = choose(role,memory,z)
        g = traces[a,i,name]
        selected[a,i] = g
        update = None
        if role not in ('zero','reset','frozen') and (z is not None or role=='last'):
            update = evidence(g,role)
            if update:
                memory.append((z,update['value']))
        history.append(dict(case=a,index=i,key=z,policy=name,score=g['returns'],write=update))
    return selected,history


def contrast(base,test):
    rows = [s.compare(base[u],test[u]) for u in ORDER]
    return dict(rows=rows,gains=sum(r['net']>0 for r in rows),losses=sum(r['net']<0 for r in rows),
                changes=sum(r['change'] is not None for r in rows),net=sum(r['net'] for r in rows),
                improvement=sum(r['delta'] for r in rows))


def assess(p,c):
    a,b = p['cold'],p['reset']
    return dict(cold=c['cold_reset']['net']>=2 and a['total']>=b['total']+2 and a['zeros']<=b['zeros']
            and a['median']>=b['median'] and a['total']>=p['blocked']['total']-2
            and sum(x>y for x,y in zip(a['by_twist'],b['by_twist'],strict=True))>=2,
        prior=p['warm']['first']>=a['first']+2 and p['warm']['total']>=a['total'] and p['warm']['zeros']<=a['zeros'],
        complementary=all(c['both_'+k]['improvement']>=2 and c['both_'+k]['net']>=2 for k in ('wins','faults')))


def diagnostic(traces):
    # Post-hoc bound only. The learner never reads other trajectories.
    best = [max(traces[a,i,r]['returns'] for r in job.ROLES) for a,i in ORDER]
    return dict(scores=best,zeros=best.count(0),median=float(np.median(best)),total=sum(best))


def failures(groups):
    records = []
    for a,i in ORDER:
        g = groups[a,i]
        p = g['points'][-1]
        assert p['reason']=='arm_fault'
        t = p['placements']['delivered'][-1]
        w = p['windows'][-1]
        records.append(dict(case=a,index=i,score=g['returns'],reason=p['terminal']['reason'],
            contact=t['near_contact'] is not None,observed=bool(w.get('outgoing')),
            earned=len(p['windows'])>1,measurement=any(n==len(g['impulse']['choices'])-1 and r['estimate'] is not None
            for n,_,r in g['impulse']['updates'])))
    return records


def report():
    sys.setrecursionlimit(5000)
    files = {Path(__file__),PLAN,s.ROOT/'results.json',Path(vision.__file__),Path(vision.v.cap.__file__)}
    prior = earlier()
    traces,frames,commands,cpu = catalog(files)
    groups,history = {},{}
    for role in ROLES:
        groups[role],history[role] = play(ORDER,role,traces,frames,prior)
    groups['blocked'],history['blocked'] = play(BLOCK,'cold',traces,frames,prior)
    groups['direction'] = {(a,i):traces[a,i,'positive' if job.ANGLES[a]>0 else 'negative'] for a,i in ORDER}
    panels = {}
    for name,g in groups.items():
        p = s.audit.summarize([g[u] for u in BLOCK])
        p['terminal'] = failures(g)
        p['rounds'] = [sum(g[a,i]['returns'] for a in range(4)) for i in range(4)]
        p['first'] = p['rounds'][0]
        p['revisit'] = p['total']-p['first']
        panels[name] = p
    pairs = {'cold':['reset','zero','last','pixels','blocked','direction'],'both':['wins','faults','zero'],
             'warm':['cold','frozen','direction'],'wins':['zero'],'faults':['zero']}
    c = {a+'_'+b:contrast(groups[b],groups[a]) for a,refs in pairs.items() for b in refs}
    return dict(panels=panels,matched=c,criteria=assess(panels,c),prior=[list(v) for v in prior],history=history,
                hindsight=diagnostic(traces),commands=commands,cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['criteria'],r['commands'],r['cpu'])
    for role,p in r['panels'].items():
        print(role,*[p[k] for k in ('total','median','zeros','rounds','by_twist','replies')])
    for role,v in r['matched'].items():
        print(role,v['gains'],v['losses'],v['changes'],v['improvement'])
