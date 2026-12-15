"""CL186. Hindsight teacher. Predict loaded joint arrival before ordering impact poses."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import loaded_travel_score as learned
from .early_faces import (trial,advance,stand,LEAD,_read,_write,digest,drive,simple,source,
                          window,opening)

ROOT = Path('artifacts/cl186_ranked_faces')
ROLES = ('static','capped','learned')


def choose(cost,pool,lo,valid):
    queues = [[],[]]
    cells = set()
    for j in np.argsort(cost,kind='stable'):
        sign = int(pool[j,7]>=0.)
        if len(queues[sign])>=12:
            continue
        cell = (sign,*np.floor((pool[j,8:10]-lo[1:3])/.18))
        if cell in cells or not valid(j):
            continue
        cells.add(cell)
        queues[sign].append(int(j))
    if not cells:
        return np.array([],dtype=int)
    order = sorted([k for k in range(2) if queues[k]],key=lambda k:cost[queues[k][0]])
    return np.array([queues[k][i] for i in range(12) for k in order if i<len(queues[k])][:12])


def rank(g,arm,bank,tree,limits,arena,guard,path,initial,lead,ref,prefix,memory):
    l = g.L
    try:
        hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),initial[:5]][None],limits)
    except ValueError as exc:
        if 'need at least one array to concatenate' not in str(exc):
            raise
        hits = np.empty((0,19))
    hits = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    viable = simple.candidates(hits,hits[:,7:12],limits,arm,l)
    pool = viable[advance.travel(viable,initial[:5],lead/60,l.S.SPEED)]
    counts = [len(hits),len(viable),int(sum(pool[:,7]<0)),int(sum(pool[:,7]>=0))]
    if not len(pool):
        return {},counts+[0,0]
    rates = np.stack([drive.T.drive(arm,r) for r in pool])
    n = len(rates)
    tapes = np.stack([window.movement(ref,limits,prefix,pool,rates,w) for w in (lead,0)])
    flat = tapes[:,:,LEAD-lead:].reshape(2*n,lead+32,5)
    t = lead+np.rint(pool[:,0]*60).astype(int)
    x,p = learned.model.features(np.tile(initial[:5],(2*n,1)),np.tile(initial[5:],(2*n,1)),
                                 flat,np.tile(t,2),limits)
    cap = p['capped']
    pred = memory.read(x,cap)
    def error(q):
        return abs(q.reshape(2,n,2)-pool[None,:,7:9]).max(2)
    err = error(pred)
    feasible = err.min(0)<=.45
    counts += [int(np.count_nonzero(feasible&(pool[:,7]<0))),int(np.count_nonzero(feasible&(pool[:,7]>=0)))]
    checked = {}
    def valid(j):
        if j not in checked:
            r = pool[j]
            checked[j] = drive.T.u.static(arena,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
        return checked[j]
    out = {}
    for k,e in enumerate([np.zeros_like(err),error(cap),err]):
        cost = simple.cost(pool)+(e.min(0)/.18)**2
        ix = choose(cost,pool,limits[1],valid)
        when = e[:,ix].argmin(axis=0)
        out[k] = dict(target=pool[ix],rate=rates[ix],late=when,cost=cost[ix],id=ix,
                      estimated=err[when,ix],u=tapes[when,ix])
    return out,counts


def run(core):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2362_face_access as g
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    d,b,_,_,files = trial.archives()
    src = learned.ROOT/'results.json'
    assert all(digest(k)==v for k,v in _read(src)['pins'].items())
    mem,meta = learned.fit(*learned.load(files)[:4])
    assert meta==_read(src)['training']
    bank0,ix = source.initial(d,b)
    cases = ix[~bank0['outcome'][ix,:,0].any(1)&~np.isin(d['launch'][ix],meta['launches'])]
    assert len(cases)==14 and np.all(b['start_pad'][cases]==0)
    cuts = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = stand.setup(t)
    opening.geometry(arena.model,'stock')
    guard = ArmClearance(arena.model)
    l = g.L
    flight = l.B.H.native.NativeBallFlight(arena)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    files.update([Path(__file__),ROOT/'PROTOCOL.md',l.S.body.MODEL,src])
    files.update(Path(o.__file__) for o in (learned,learned.model,learned.early,opening,source,trial,advance,window,
                 stand,t.A,g,l,l.S,l.S.body,l.B.H.native,long,drive,simple,drive.T,drive.T.u))
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),patch.object(advance,'LEAD',LEAD),
          patch.object(window,'LEAD',LEAD),patch.object(drive,'extended',advance.extended)):
        for i in cases:
            s = cuts[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            lead = int(b['lead'][i])
            c.restore(arena)
            p = flight.path(arena.ball,arena.velocity,arena.spin,1,bounced=bool(s['received']),horizon=.92)
            p[:,0] -= LEAD/60
            path = p[(p[:,0]>=0.)&(p[:,2]>=-1.82)]
            base = b['u'][i,:1]
            selected,counts = rank(g,arm,bank,tree,m.limits,arena,guard,path,b['at_cue'][i],lead,s['ref'],
                                   base[0,:LEAD],mem['all'])
            n = len(selected[0]['id']) if selected else 0
            fields = dict(id=np.array([-1]),late=np.array([-1]),u=base,cost=np.array([np.nan]),
                          target=np.full((1,21),np.nan),rate=np.full((1,5),np.nan),estimated=np.array([np.nan]))
            z = {k:np.concatenate([v]+[r[k] for r in selected.values()]) for k,v in fields.items()}
            assert len(z['u'])==1+3*n and np.max(abs(z['u']))<=.800000001
            obs = drive.measure(t,arena,sim,c,bool(s['latch']),z['u'])
            np.testing.assert_array_equal(obs['approach'][0],b['approach'][i,0])
            np.testing.assert_array_equal(obs['survived'][0,4],b['outcome'][i,0,0])
            rows.append(dict(index=np.full(len(z['u']),i),role=np.r_[-1,np.repeat(np.arange(3),n)],
                             counts=np.tile(counts,(len(z['u']),1)),**z,**obs))
            print(i,counts,n,obs['survived'][:,4].sum(),obs['survived'].all(1).sum(),flush=True)
    dest = ROOT/'responses.npz'
    np.savez_compressed(dest,limits=m.limits,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    run(int(sys.argv[1]))
