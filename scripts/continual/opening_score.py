"""CL111. Match incoming offers and reconstruct every active nominal motor output."""
from pathlib import Path
import sys
import numpy as np
from . import opening as job,live_impulse_score as old
from .opening import ROOT,paired,_read,_write,digest


def compare(a,b):
    x,y = [old.audit.live_score.first(g) for g in (a,b)]
    assert x['card']==y['card'] and x['shot']==y['shot']
    s,t = [p['placements']['delivered'][0] for p in (x,y)]
    assert s['far_contact']==t['far_contact']
    for field in ('ball','velocity','spin'):
        np.testing.assert_allclose(s['near_bounce'][field],t['near_bounce'][field],rtol=0.,atol=1.e-9)
    u,v = x['windows'][0],y['windows'][0]
    assert u['t']==v['t']
    count = min(16,len(u['ticks']),len(v['ticks']))
    def error(first,second):
        return float(np.max(abs(np.subtract(first,second))))
    h = u['t']
    return dict(launch=x['card']['id'],start=h,won=[p['credit'][0]['legal'] for p in (x,y)],
                amount=[g['impulse']['choices'][0] for g in (a,b)],
                touched=[bool(d.get('near_contact')) for d in (s,t)],
                optical=error(u['ticks'][0]['x'],v['ticks'][0]['x']),
                encoder=error(u['ticks'][0]['q'],v['ticks'][0]['q']),
                command=error(x['actions'][h:h+count],y['actions'][h:h+count]))


def game_set(role,arm,shift,F,bank,limits,files):
    from scripts.experimental import tt462_streak_match as match
    items = []
    time,commands = 0.,0
    for slot in range(4):
        root = job.folder(slot,role)
        plan,meta,geo = [root/name for name in ('protocol.json','fixed.json','geometry.json')]
        files.update([plan,meta,geo])
        p,r,details = map(_read,[plan,meta,geo])
        assert details['settings']['length']==dict(stock=.092,long=.098)[role]
        assert p==job.protocol(slot,role) and all(digest(k)==h for k,h in p['pins'].items())
        assert r['protocol']==digest(plan) and len(r['files'])==4
        time += r['cpu']
        for i,h in enumerate(r['files']):
            src = root/f'fixed-{i:02}.json.gz'
            assert h==digest(src)
            g = _read(src)
            assert g['protocol']==r['protocol'] and g['start']==g['end']==p['start'] and g['complete']
            assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
            view = root/f'grip-{i:02}.npz'
            assert g['impulse']['grip']==digest(view)
            files.update([src,view])
            a = old.replay(arm,shift,'zero',g,0.,F,bank,limits)
            assert a['before']==a['after']==a['active']==0
            commands += a['commands']
            items.append(g)
    return items,time,commands


def summary(items):
    x,y = np.array([r['won'] for r in items]).T
    return dict(openings=[int(x.sum()),int(y.sum())],gains=np.flatnonzero(~x&y).tolist(),
                losses=np.flatnonzero(x&~y).tolist(),same_camera=sum(r['optical']==0 for r in items),
                same_commands=sum(r['command']<1.e-8 for r in items),records=items)


def report(complete=True):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body
    limits_file = old.base.deck.live_wing.w.m.cap.DATA
    prior = paired.ROOT/'results.json'
    files = {Path(__file__),Path(old.__file__),Path(old.audit.__file__),F.BANK,limits_file,old.sensor.entry.DATA,prior}
    previous = _read(prior)
    assert all(digest(k)==v for k,v in previous['pins'].items())
    groups = dict(switched=[])
    for slot in range(4):
        path = paired.folder(slot,'ordinary')
        for i,h in enumerate(_read(path/'fixed.json')['files']):
            src = path/f'fixed-{i:02}.json.gz'
            assert h==digest(src)
            files.update([src,path/'fixed.json'])
            groups['switched'].append(_read(src))
    with np.load(F.BANK) as f,np.load(limits_file) as g,np.load(old.sensor.entry.DATA) as v:
        args = body.Arm(),v['shift'],F,dict(f),g['limits'],files
    cpu,commands,results = {},{},{}
    for role in ('stock','long'):
        if role=='long' and not (extend and complete):
            break
        groups[role],cpu[role],commands[role] = game_set(role,*args)
        for earlier in groups:
            if earlier==role:
                continue
            rows = [compare(a,b) for a,b in zip(groups[earlier],groups[role],strict=True)]
            results[earlier+'_'+role] = summary(rows)
        if role=='stock':
            x,y = results['switched_stock']['openings']
            extend = y-x>=3
    panels = {k:old.audit.summarize(v) for k,v in groups.items()}
    assert panels['switched']['scores']==previous['panels']['ordinary']['scores']
    return dict(panels=panels,comparisons=results,extend=extend,cpu=cpu,commands=commands,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    first = 'first' in sys.argv
    d = report(not first)
    _write(ROOT/('first.json' if first else 'results.json'),d)
    print(d['extend'],d['cpu'],d['commands'])
    for k,p in d['panels'].items():
        print(k,p['scores'],p['movement']['opening'],p['movement']['ongoing'])
    print({k:{n:item for n,item in v.items() if n!='records'} for k,v in d['comparisons'].items()})
