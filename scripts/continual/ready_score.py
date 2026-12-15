"""CL053. Check post-credit public controls and distinguish lift from reach."""
from pathlib import Path
import numpy as np
from . import ready_shoulder as rd
from .live_score import _read,_write,digest,first,ROOT as OLD


def verify_commands(pt,z):
    changed = 0
    for k,c in enumerate(pt['credit']):
        if k+1==len(pt['credit']):
            assert not c.get('recovery')
            continue
        assert c['legal']
        log = c['recovery']
        assert [row[0] for row in log]==list(range(c['t']+1,pt['windows'][k+1]['t']))
        for j,ref,stride,lo,hi in log:
            assert abs(z[j,15]-ref)<1e-10
            assert abs(stride-5.2/60)<1e-12
            assert pt['actions'][j][1]==rd.command(ref,stride,lo,hi)
            changed += 1
    return changed


def nearest(z,t,end):
    gap = z[t:end,:3]-z[t:end,3:6]
    distance = np.linalg.norm(gap,axis=1)
    i = int(np.argmin(distance))
    return dict(tick=t+i,offset=gap[i].tolist(),distance=float(distance[i]))


def boundary(pt,k):
    contact = pt['placements']['delivered'][k].get('near_contact')
    return contact['step'] if contact else pt['terminal']['step']


def check(x,y,before,after):
    from scripts.experimental.tt1065_rotary_transfer import Arm
    a,b = x['credit'][0],y['credit'][0]
    assert a['t']==b['t'] and a['legal'] and b['legal']
    assert x['actions'][:a['t']+1]==y['actions'][:b['t']+1]
    m,n = [p['placements']['delivered'][1] for p in (x,y)]
    assert m['far_contact']==n['far_contact'] and m['near_bounce']==n['near_bounce']
    assert x['counted_times'][0]==y['counted_times'][0]
    t = x['windows'][1]['t']
    assert t==y['windows'][1]['t']
    end = min(boundary(x,1),boundary(y,1))
    np.testing.assert_allclose(before[t:end,:3],after[t:end,:3],atol=1e-10,rtol=0.)
    old,new = [nearest(z,t,end) for z in (before,after)]
    j = old['tick']
    arm = Arm()
    def height(k):
        return arm.pose(np.array([z[k,9:14] for z in [before,after]]))[:,2]
    return dict(launch=x['card']['id'],award=a['t'],onset=t,comparison=j,old=old,new=new,
                shoulder=float(after[t,10]-before[t,10]),
                onset_lift=float(np.diff(height(t))[0]),remaining_lift=float(np.diff(height(j))[0]),
                physical_lift=float(after[j,5]-before[j,5]),
                wins=[p['credit'][1]['legal'] for p in (x,y)],
                contact=[bool(d.get('near_contact')) for d in (m,n)])


def report():
    from scripts.experimental.tt1065_rotary_transfer import MODEL
    release = rd.ROOT/'direct'
    plan = _read(release/'protocol.json')
    assert all(digest(k)==v for k,v in plan['pins'].items())
    archive = _read(OLD/'results.json')['roles']['all']
    high = {(r['i'],r['j'],r['k']):r['arrival']['optical_height']>1.04 for r in archive['rows'] if r['k']}
    info,controls,rows,series,review = {},0,[],[],[]
    files = [Path(__file__).resolve().relative_to(Path.cwd()),OLD/'results.json',MODEL]
    for role,folder in (('original',rd.BASE),('prepared',release)):
        meta = rd.ROOT/f'{role}.json'
        data = rd.ROOT/f'{role}.npz'
        w = _read(meta)
        assert w['source']==digest(folder/'fixed.json') and digest(data)==w['data']
        assert w['checker']==digest('scripts/continual/ready_trace.py')
        files += [meta,folder/'fixed.json']
        result = _read(folder/'fixed.json')
        games = []
        with np.load(data) as traces:
            for i,h in enumerate(result['files']):
                src = folder/f'fixed-{i:02}.json.gz'
                assert digest(src)==h
                g = _read(src)
                assert g['start']==g['end']==plan['start']
                games.append((first(g),traces[f"{i}_{first(g)['point_index']}"]))
                for j,p in enumerate(g['points']):
                    z = traces[f'{i}_{j}']
                    if role=='prepared':
                        controls += verify_commands(p,z)
                    for k,window in enumerate(p['windows']):
                        if k==0:
                            continue
                        t = window['t']
                        np.testing.assert_allclose(z[t,9:14],window['ticks'][0]['q'][:5],atol=1e-10)
                        if role=='original':
                            end = boundary(p,k)
                            review.append(dict(i=i,j=j,k=k,high=high[i,j,k],t=t,
                                won=p['credit'][k]['legal'],contact=bool(p['placements']['delivered'][k].get('near_contact')),
                                **nearest(z,t,end)))
        series.append(games)
        info[role]=dict(cpu=result['cpu'],replay=w['cpu'],scores=result['stats']['scores'],
                        deliveries=result['coverage']['deliveries'],answered=result['coverage']['answered'])
    for i,((a,before),(b,after)) in enumerate(zip(*series)):
        rows.append(dict(high=high[i,a['point_index'],1],**check(a,b,before,after)))
    assert len(rows)==4
    extend = (any(r['high'] and not r['contact'][0] and r['contact'][1] for r in rows)
              or sum(not r['high'] and all(r['wins']) for r in rows)>=2)
    return dict(info=info,rows=rows,controls=controls,extend=extend,review=review,
                pins={str(f):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(rd.ROOT/'results.json',out)
    print(out['info'],out['controls'],out['extend'])
    for r in out['rows']:
        print(r['launch'],r['wins'],r['contact'],[round(r[k],4) for k in (
              'shoulder','onset_lift','remaining_lift','physical_lift')],np.round(r['old']['offset'],3))
    for r in out['review']:
        if r['high']:
            print(r['i'],r['k'],r['tick']-r['t'],r['contact'],np.round(r['offset'],3))
