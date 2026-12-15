"""CL175. Two geometric tests for informative fifth-packet observations."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import camera_games_score as catalog,after_drop,impact_readout_score as source
from . import local_response as local,impulse_roll,impact_readout as reader
from .impact_readout import digest,_read,_write

ROOT = Path('artifacts/cl175_edge_feedback')
SCREENS = ('all','radius','handle','either','entry','wins')


def observe(arm,q,offset,n,jump,entered,legal):
    frame = local.vectors(arm,q,0.)
    radius = float(np.linalg.norm(np.cross(n,offset)))
    axial = float(abs(jump@frame[2])/max(1.e-9,np.linalg.norm(jump)))
    inside,aligned = radius<=.076,axial<=.1
    flags = dict(all=True,radius=inside,handle=aligned,either=inside and aligned,
                 entry=bool(entered),wins=bool(legal))
    return dict(value=impulse_roll.angle(arm,q,jump),radius_m=radius,axial=axial,allow=flags)


def measurement(arm,m,target,legal):
    if m is None or not np.isfinite(target).all():
        return None
    return observe(arm,m['q'],m['offset'],m['n'],target-m['incoming'],m['entered'],legal)


def from_game(arm,shift,w,legal):
    m = reader.encounter(arm,shift,w['ticks'])
    if m is None:
        return None
    y = reader.labels(m['time'],w['t'],w.get('outgoing',[])[:5])[0][1]
    return measurement(arm,m,y,legal)


def assessment(reading,truth,legal):
    error = None if reading is None else abs(reading['value']-truth)
    return dict(reading=reading,legal=bool(legal),error=error)


def archive(arm,d):
    rows = []
    for i,a in enumerate(d['a']):
        truth = 0.
        if a>=3:
            truth = (reader.grip.live if a==3 else reader.grip).ANGLES[d['slot'][i]]
        m = {name:d[name][i] for name in ('q','offset','n','incoming','entered')}
        read = measurement(arm,m,d['target'][i,1],d['won'][i])
        rows.append(assessment(read,truth,d['won'][i]))
    return rows


def games(arm,shift,folder,tools,roles,files):
    meta = folder/'results.json'
    files.add(meta)
    summary = _read(meta)
    assert all(digest(k)==h for k,h in summary['pins'].items())
    for slot,truth in enumerate(tools):
        for name in roles:
            path = folder/f'case-{slot}'/name/'direct'
            info = path/'fixed.json'
            files.add(info)
            assert digest(info)==summary['pins'][str(info)]
            for i,sig in enumerate(_read(info)['files']):
                src = path/f'fixed-{i:02}.json.gz'
                files.add(src)
                assert digest(src)==sig
                for _,p,_,w,c in catalog.audit.packets(_read(src)):
                    legal = c['legal']
                    reading = from_game(arm,shift,w,legal)
                    yield ((slot,i),name),p['card']['id'],assessment(reading,truth,legal)


def grade(rows):
    def counts(which):
        good = [v for v in rows if v['reading'] and v['reading']['allow'][which]]
        errors = [v['error'] for v in good]
        bad = sum(x>.06 for x in errors)
        return dict(n=len(errors),large=bad,useful=len(errors)-bad,mae=float(np.mean(errors)) if errors else None)
    return dict(n=len(rows),missing=sum(v['reading'] is None for v in rows),
                **{k:counts(k) for k in SCREENS})


def breakdown(rows):
    return dict(total=grade(rows),wins=grade([v for v in rows if v['legal']]),
                faults=grade([v for v in rows if not v['legal']]))


def diagnostic(arm,shift,files):
    inputs,anchor,records,_,_ = catalog.catalog(files)
    evidence = {}
    for key,launch,r in games(arm,shift,catalog.ROOT,catalog.job.TOOLS,catalog.OFFSETS,files):
        if key in evidence:
            continue
        v = r['reading']
        assert launch==records[key]['launch'] and (v and v['value'])==records[key]['reading']
        evidence[key] = v
    groups = {}
    control = _read(catalog.ROOT/'results.json')['groups']
    for k,poses in catalog.SCENES.items():
        order = catalog.schedule(poses)
        choices = {}
        for screen in SCREENS:
            data = {key:dict(v,reading=v['reading'] if evidence[key] and evidence[key]['allow'][screen] else None)
                    for key,v in records.items()}
            by_role = {}
            for role in ('context','local_last'):
                trial = catalog.play(role,order,inputs,anchor,data)
                base = control[k]['stats'][role]
                if screen=='all':
                    for v,w in zip(trial['history'],base['history'],strict=True):
                        assert v['move']==w['move'] and v['total']==w['total']
                by_role[role] = dict(openings=trial['openings'],total=trial['total'],seen=trial['seen'],
                        effect=catalog.contrast(trial,base),
                        nominal_losses=catalog.contrast(trial,control[k]['stats']['frozen'])['last_losses'])
            choices[screen] = by_role
        groups[k] = choices
    return groups


def passes(g,k):
    a,b = g['total']['all'],g['total'][k]
    return a['large']>=2 and 2*b['large']<=a['large'] and b['useful']>=.80*a['useful']


def report():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    d,_,src = source.load()
    files = set(src)|{ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,reader.gap.DATA}
    files.update(Path(o.__file__) for o in (catalog,after_drop,reader,impulse_roll,local,body))
    with np.load(reader.gap.DATA) as f:
        shift = f['shift']
    start = process_time()
    orig = archive(arm,d)
    replay = [v for _,_,v in games(arm,shift,after_drop.ROOT,after_drop.TOOLS,after_drop.ROLES,files)]
    sections = dict(archive=breakdown(orig),neutral=breakdown([r for r,a in zip(orig,d['a']) if a<3]),
                    rotated=breakdown([r for r,a in zip(orig,d['a']) if a>=3]),replay=breakdown(replay))
    passed = {k:all(passes(sections[g],k) for g in ('archive','replay')) for k in ('radius','handle','either')}
    diag = diagnostic(arm,shift,files)
    return dict(sections=sections,passed=passed,diagnostic=diag,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for k,v in r['sections'].items():
        g = v['total']
        print(k,g['n'],g['missing'],{s:[g[s]['large'],g[s]['useful'],round(g[s]['mae'],4)] for s in SCREENS})
    for k,v in r['diagnostic'].items():
        print(k,{s:[[g['openings'],g['total'],g['nominal_losses']] for g in u.values()] for s,u in v.items()})
