"""Factor the extra preparation for four late TT1396 left blocks."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt1386_low_block as M
from .tt4_transfer_trial import _hash, _read, _write

ORIGINAL = Path('artifacts/tt1396_marked_block')
ROOT = Path('artifacts/tt1410_short_preparation')
PLAN = ROOT/'protocol.json'
P, L = M.P, M.D.L
MODES = ('original','pan','wrist','both','reverse')


def cases():
    for path in sorted(ORIGINAL.glob('fixed-*.json.gz')):
        for pt in _read(path)['points']:
            for k,w in enumerate(pt['windows']):
                if pt['credit'][k].get('eligibility',{}).get('low_block'):
                    yield int(path.name[6:8]),pt,k,w


def delay(pt,t):
    return t-max(e['step'] for e in pt['events'] if e['step']<=t
                 and e.get('collider')=='rival_racket' and e['kind']=='separation')


def design():
    files = [Path(__file__), ORIGINAL/'protocol.json', *sorted(ORIGINAL.glob('fixed-*.json.gz')),
             M.R.rotary.MODEL, *[Path(mod.__file__) for mod in (M,L,P.E,P.V)]]
    return dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Known failures. All TT1396 low blocks with at most 14 controls since rival '
        'separation. Compare pan, wrist bend, both and opposite during controls -12 to -10 '
        'relative to archived onset, then original preparation increments and TT1396 block '
        'from the changed references. Fix archived vision. This is a retrospective assay '
        'of the preparation deficit using privileged timing, no deployment or game test.',
        gate='Expect both to reduce offset versus original and opposite on at least 3/4, '
        'and restore at least one of the two failed follow-ups.',modes=list(MODES))


def tapes(m,arm,pt,w):
    t = w['t']
    pre = np.array(pt['actions'][t-12:t])[:,:5]
    tape = np.zeros((len(MODES),32,5))
    tape[:,:12] = pre
    tape[[1,3],:3,0] = .8
    tape[[2,3],:3,3] = -.8
    tape[4,:3,0],tape[4,:3,3] = -.8,.8
    stride,lo,hi = [a[:5] for a in m.limits]
    ref = np.tile(w['pre'][-12]['ref'][:5],(len(tape),1))
    for j in range(12):
        ref = np.clip(ref+tape[:,j]*stride,lo,hi)
    np.testing.assert_allclose(ref[0],w['ticks'][0]['ref'][:5], atol=1.e-12)
    block = M.Block(arm.coef,np.tile(_read(ORIGINAL/'protocol.json')['fixed'],(len(tape),1)))
    for j in range(20):
        tape[:,12+j] = block.step(j,w['ticks'][j]['x'],ref,m.limits)
        ref = np.clip(ref+tape[:,12+j]*stride,lo,hi)
    np.testing.assert_allclose(tape[0],np.array(pt['actions'][t-12:t+20])[:,:5],atol=1.e-12)
    return tape


def trial(a,sim,m,arm,slot,pt,k,w):
    end = L.prefix(a,pt,k,-12)
    q,prev,ref = map(np.array,(w['pre'][-12]['q'],w['pre'][-13]['q'],w['pre'][-12]['ref']))
    np.testing.assert_array_equal(a.joints,q)
    args = (np.zeros_like(m.actor.gain),q,prev,ref,m.limits[0])
    tape = tapes(m,arm,pt,w)
    trace = np.full((len(tape),120,17),np.nan)
    call = sim.trajectories
    with P.V.referee(P.V.table_contact(pt['events'],end)),patch.object(
            sim,'trajectories',lambda *a,**kw:call(*a,traces=trace,**kw)):
        z = P.E.measure(sim,args,tape)
    idx = next(i for i,e in enumerate(pt['events']) if e['kind']=='contact' and e['step']>w['t'])
    sep = pt['events'][idx+1]
    np.testing.assert_allclose(z['exit'][0,2:5],sep['velocity'],atol=1.e-7)
    np.testing.assert_allclose(trace[0,12,6:11],w['ticks'][0]['q'][:5],atol=1.e-9)
    assert z['legal'][0]==pt['credit'][k]['legal']
    e = z['approach']
    radii = np.linalg.norm(np.cross(e[:,1:4]-e[:,4:7],e[:,7:10]),axis=1)
    row = dict(slot=slot,leg=k,delay=delay(pt,w['t']),launch=pt['card']['id'],
        legal=z['legal'].tolist(),radius_mm=np.where(e[:,18]>0,radii*1000,-1.).tolist(),
        onset_q=trace[:,12,6:11].tolist(),departure=z['exit'][:,2:5].tolist(),
        approach=e.tolist(),u=tape.tolist())
    print(slot,k,row['legal'],np.round(row['radius_mm']),np.round(row['departure'],1),flush=True)
    return row


def run():
    ROOT.mkdir(exist_ok=True)
    if not PLAN.exists():
        _write(PLAN,design())
    assert design()==_read(PLAN)
    start = process_time()
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    sim = P.cache._env(a).engine.predict
    m,arm = P.T.motor('prior'),M.R.rotary.Arm()
    rows = []
    for slot,pt,k,w in cases():
        if delay(pt,w['t'])<=14:
            assert delay(pt,w['t'])>=12
            with L.course(a):
                rows.append(trial(a,sim,m,arm,slot,pt,k,w))
    assert len(rows)==4
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))
    print('cpu',process_time()-start)


if __name__=='__main__':
    run()
