"""CL103. Check what part of stock evidence survives a change of mount."""
from collections import Counter
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import reach_audit as job,stand
from .reach_audit import ROOT,_read,_write,digest

# Any rotation of the disk. Allow even the full handle extension in any direction.
BOUND = np.hypot(.076,.006)+.020+.006


def witness(cert,stock,cells):
    if 'atlas' not in cert:
        assert 'witness_release' in cert
    label = cert.get('atlas','TT256')
    if label=='TT273':
        row = cells.atlas().records[tuple(cert['cell'])][cert['witness_index']]
    elif label=='TT261':
        row = cells.stock.atlas().sectors[cert['sector']][0][cert['support_index']]
    else:
        assert label=='TT256'
        row = stock.rows[cert['support_index']]
    if label=='TT256':
        assert row['release']==cert['witness_release']
    else:
        assert row['program']==cert['program']
    point = np.array(cert['state'][1:4])
    blade,n = [np.array(row[k]) for k in ('blade','normal')]
    r = point-blade-.026*n
    np.testing.assert_allclose(r@n,0.,atol=1.e-9)
    np.testing.assert_allclose(np.linalg.norm(r),cert.get('radial_m',cert.get('radius_m')),atol=1.e-9)
    np.testing.assert_allclose(-n@cert['state'][4:7],cert['inward_mps'],atol=1.e-9)
    return label,point,blade


def closest(center,xyz):
    low,delta = xyz[:-1],np.diff(xyz,axis=0)
    u = np.clip(((center-low)*delta).sum(1)/(delta**2).sum(1),0.,1.)
    return float(np.min(np.linalg.norm(low+delta*u[:,None]-center,axis=1)))


def record(cells,stock,flight,key,p,w):
    k = key[-1]
    request = p['placements']['requested'][k]
    delivery = p['placements']['delivered'][k]
    preview = request.get('preview') or {}
    cert = preview.get('reach_certificate')
    depth = -delivery['near_bounce']['ball'][1]
    t = w['t']
    last = p['windows'][k-1]
    lead = next((len(w['pre'])-i for i,s in enumerate(w['pre']) if s['x'] and s['x'][4]<-.85),0)
    assert t-len(w['pre'])>60*delivery['far_contact']['time']
    def first_cue():
        return next((len(w['pre'])-i for i,s in enumerate(w['pre']) if s['x'] and
                     s['x'][4]<-.85 and s['x'][1]<-.15),0)
    start,final = w['pre'][-job.LEAD],w['ticks'][0]
    q = lambda tick:np.array(tick['q'][:5])
    def lag(tick):
        return np.linalg.norm(tick['ref'][:5]-q(tick))
    row = dict(index=key.tolist(),launch=p['card']['id'],depth=depth,paid=p['credit'][k]['legal'],
            touch=delivery.get('near_contact') is not None,proof=None,selected=request['selected_index'],
            previous_window=t-last['t']-len(last['ticks']),previous_out=t-last['outgoing'][0][0] if last['outgoing'] else None,
            far_contact=t-60*delivery['far_contact']['time'],early_incoming=lead,cue=first_cue(),
            to_bounce=delivery['near_bounce']['time']*60-t,
            motion=np.linalg.norm(q(final)-q(start)),lag0=lag(start),lag=lag(final))
    if not cert:
        return row
    label,point,blade = witness(cert,stock,cells)
    event = next(e for e in p['events'] if e['time']>=delivery['near_bounce']['time'] and
                 e.get('collider')=='table' and e['kind']=='separation')
    path = flight.path(*(event[o] for o in ('ball','velocity','spin')),1,bounced=True,horizon=1.)
    assert len(path)>1 and np.diff(path[:,0]).max()<.003
    xyz = path[:,1:4]
    translated = blade+stand.DELTA
    row.update(proof=label,tagged='atlas' in cert,point=point.tolist(),blade=blade.tolist(),
               stock_point=float(np.linalg.norm(point-blade)),stand_point=float(np.linalg.norm(point-translated)),
               stock_nearest=closest(blade,xyz),stand_nearest=closest(translated,xyz),last_y=path[-1,2])
    return row


def summary(rows):
    check = [r for r in rows if r['proof']]
    def distribution(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return [float(v) for v in np.percentile(values,[0,50,100])] if values else []
    summary = dict(n=len(rows),legal=sum(r['paid'] for r in rows),touched=sum(r['touch'] for r in rows),
                   proofs=dict(Counter(r['proof'] or 'missing' for r in rows)),untagged=sum(not r['tagged'] for r in check),
                   later=sum(r['selected']>0 for r in rows))
    for k in ('stock_point','stand_point','stock_nearest','stand_nearest'):
        summary[k] = dict(in_range=sum(int(r[k]<=BOUND) for r in check),
                          paid_outside=sum(int(r[k]>BOUND and r['paid']) for r in check),range=distribution(k))
    for k in ('previous_window','previous_out','far_contact','cue','to_bounce','lag','lag0','motion','early_incoming'):
        summary[k] = distribution(k)
    return summary


def report():
    start = process_time()
    from scripts.experimental import tt273_cell_opponent as cells,tt37_opponent as live,tt29_partner_fast as native
    files = {Path(__file__),cells.ATLAS,cells.ROUTES,cells.stock.ROUTE_INDEX,Path(native.__file__).with_suffix('.cpp')}
    files.update(Path(o.__file__) for o in (live,native,cells,cells.stock,job,stand))
    stock = cells.stock.load_atlas()
    arena = live.arena()
    rows = []
    cpu = 0.
    try:
        flight = native.NativeBallFlight(arena)
        for a in range(2):
            for slot in range(4):
                cpu += _read(ROOT/f'cuts-{a}-{slot}.json')['cpu']
                for d,n,p,w,amount in job.records(a,slot,files):
                    rows.append(record(cells,stock,flight,d['index'][n,:5],p,w))
    finally:
        arena.close()
    cases = dict(all=rows,cl098=rows[:23],cl101=rows[23:],
                 shallow=[r for r in rows if r['depth']<1.1],deep=[r for r in rows if r['depth']>=1.1])
    assert len(rows)==45 and [r['index'][0] for r in rows]==[0]*23+[1]*22
    assert set(r['launch'] for r in rows[:23]).isdisjoint(r['launch'] for r in rows[23:])
    return dict(rows=rows,stats={k:summary(v) for k,v in cases.items()},bound=BOUND,
                replay_cpu=cpu,cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['stats']['all'],out['cpu'])
