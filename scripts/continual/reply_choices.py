"""CL277. Precompute decisions from actual archived trajectories before branching."""
from pathlib import Path
from time import process_time
import numpy as np
from . import reply_memory as brain,reply_capture as capture,far_cue as arc,live_low as live
from .reply_capture import ROOT,src,cap,digest,_read,_write
from .reply_memory import low

ROLES = ('carry','frozen','cold','reset','wins','errors','camera','reverse')
SIMPLE = ('wait','all','broad','manual')


def observations(g,game,panel):
    for j,p in enumerate(g['points']):
        for k,w in enumerate(p['windows'][1:],1):
            prev = p['windows'][k-1]
            c = p['credit'][k-1]
            assert c['legal']
            log = prev['anticipation']
            x,ref = next((x,ref) for t,x,ref,*_ in log if t==c['t'])
            first = src.cue.samples(log,c['t'])[0][1]
            assert x is not None and len(ref)>=5
            onset = w['ticks'][0]['x']
            yield dict(index=[game,j,k],panel=panel,launch=p['card']['id'],packet=x,ref=ref,first=first,
                       onset=onset,legal=p['credit'][k]['legal'])


def predict(r,memories):
    x = r['packet']
    broad = low.begin(True,True,x)
    out = dict(wait=False,all=True,broad=broad,manual=broad and x[3]<0)
    evidence = {}
    for role,m in memories.items():
        decision,i,d = m.read(x,r['ref'],role=='reverse')
        out[role] = decision
        evidence[role] = [i,d,len(m.items)]
    return out,evidence


def teach(memories,r,practice):
    for role,m in memories.items():
        if practice:
            if role=='cold':
                continue
        elif (role in ('frozen','reset') or (role=='wins' and not r['legal'])
              or (role=='errors' and r['legal'])):
            continue
        m.observe(r['packet'],r['ref'],r['first'],r['onset'],r['legal'])


def live_uses(files):
    meta = live.ROOT/'results.json'
    files.add(meta)
    d = _read(meta)
    out = []
    for r in d['rows']:
        if not r['moves']:
            continue
        path = live.ROOT/f"panel-{r['panel']}/case-{r['slot']}/frozen/direct/fixed-{r['game']:02}.json.gz"
        assert d['pins'][str(path)]==digest(path)
        files.add(path)
        g = _read(path)
        for move in r['moves']:
            if not move['low']:
                continue
            p = next(p for p in g['points'] if p['card']['id']==move['launch'])
            w = p['windows'][move['leg']]
            out.append(dict(move,xz=brain.locate(w['ticks'][0]['x']).tolist(),
                            hit=bool(p['placements']['delivered'][move['leg']].get('near_contact'))))
    return out


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(m.__file__) for m in (brain,low,low.path,low.cam,capture,src,src.capture,src.cue,live,arc))
    practice = [r for i,(panel,_,g) in enumerate(arc.entries('cl152_arc_games','central',files))
                for r in observations(g,i,panel) if r['index'][2]>=2]
    games = [list(observations(g,i,panel)) for i,(panel,_,g) in enumerate(src.games(files))]
    seen = {r['launch'] for r in practice}
    for rows in games:
        current = {r['launch'] for r in rows}
        assert not current&seen
        seen.update(current)
    def fresh():
        m = {k:brain.Memory(k!='camera') for k in ROLES}
        for r in practice:
            teach(m,r,True)
        return m
    chain = fresh()
    out = []
    for i,rows in enumerate(games):
        if i in (0,16):
            active = fresh()
        if i==32:
            active = chain
        for r in rows:
            if r['index'][2]<2:
                continue
            use,info = predict(r,active)
            label = brain.needs_motion(r['first'],r['onset'],r['legal'])
            out.append(dict(r,need=label,use=use,evidence=info))
        for r in rows:
            if r['index'][2]>=2:
                teach(active,r,False)
                if active is not chain:
                    teach(chain,r,False)
    count = [sum(r['panel']==panel for rows in games for r in rows) for panel in range(3)]
    assert count==[55,30,29]
    trained = fresh()['carry']
    return dict(practice=len(trained.items),positive=sum(y for _,y in trained.items),count=count,
                rows=out,live=live_uses(files),cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'choices.json',d)
    print(d['practice'],d['positive'],len(d['rows']),d['live'])
    for k in (*ROLES,*SIMPLE):
        print(k,[sum(v['use'][k] for v in d['rows'] if v['panel']==i) for i in range(3)])
