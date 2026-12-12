"""Run an incremental phase-conditioned joint policy on earlier mixed starts."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from time import process_time
import sys
import numpy as np
from . import tt969_mixed_offset as B,so101_phase as R
from . import tt830_low_sighting as H,tt653_body_feedback as Body
from .tt4_transfer_trial import _read,_write,_hash

Y,G = B.Y,B.G
ROOT = Path('artifacts/tt976_phase_learning')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'experience.npz'
ORIGINAL = G.Memory
library = None


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    files = [Path(__file__),Path(R.__file__),Path(B.__file__),Path(H.__file__),Path(Body.__file__),
        B.PLAN,B.ROOT/'prior.json',B.ROOT/'summary.json',B.D.PLAN,B.D.ROOT/'audit-carry.json']
    cases = []
    for i,h in enumerate(_read(B.D.ROOT/'audit-carry.json')['result']['files']):
        f = B.D.ROOT/f'carry-{i:02}.json.gz'
        assert h==_hash(f)
        cases.append(f)
    for src,role in [(G,'combined'),(Y,'early'),(B.F,'early')]:
        f = src.ROOT/f'{role}.json'
        files.append(f)
        for i,h in zip(_read(src.PLAN)['indices'],_read(f)['files'],strict=True):
            g = src.ROOT/f'{role}-{i:02}.json.gz'
            assert _hash(g)==h
            cases.append(g)
    assert len(cases)==96
    files.extend(cases)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p['start']['phase'] = []
    p.update(experience=[str(f) for f in cases],indices=list(range(12)),roles=['phase'],
        method='First twelve TT969 assignments, already played, '
        'against the unmodified TT934 prior from the same TT957 memory. '
        'Learn from 48 TT905 plus 48 earlier broad TT919, TT934 and TT957 '
        'complete streaks. Reconstruct motor drive from commanded rate '
        'and public feedback. Use time to the receiving plane, crossing '
        'geometry, velocity, joint position, rate and reference error as '
        'one continuous key. On every valid control of the active swing '
        'read a local ridge drive from prior winning examples and adapt '
        'the blend according to nearby successes and mistakes. Preserve '
        'the old controller when unsupported. Add each actual movement '
        'to recent experience only after its outcome. No frozen solver '
        'or planning in play. Online throughout. Public replay required.',
        gate='Proceed to second block with >=2 net first saves, '
        'nondecreasing median and total and no new immediate loss. '
        'If no progress stop this readout. Do not sweep widths or '
        'regularization. Compare saved bank vs empty and frozen only '
        'if effective.')
    _write(PLAN,p)


def observe(x,q,prev,ref,gain):
    body = Body.body(q,prev,ref)
    return R.query(H.view(x),body),gain@body


def build():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    m = Y.motor('early')
    rows,counts = [],[]
    held = {c['id'] for c in p['deck']['assessment']}|set(p['deck']['continuation_ids'])
    t = process_time()
    for f in p['experience']:
        g = _read(Path(f))
        before = len(rows)
        for pt in g['points']:
            assert pt['card']['id'] not in held
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                prev = w['pre'][-1]['q']
                for j,r in enumerate(w['ticks']):
                    key,feedback = observe(r['x'],r['q'],prev,r['ref'],m.actor.gain)
                    prev = r['q']
                    if key is None:
                        continue
                    u = pt['actions'][w['t']+j]
                    rows.append(np.r_[key,feedback+u[:5],int(c['legal'])])
        counts.append(len(rows)-before)
    data = np.array(rows,dtype='<f4')
    assert np.isfinite(data).all()
    np.savez_compressed(BANK,rows=data)
    print(data.shape,int(sum(data[:,-1])),round(process_time()-t,1),flush=True)
    _write(ROOT/'bank.json',dict(protocol=_hash(PLAN),digest=_hash(BANK),counts=counts,
        wins=int(sum(data[:,-1])),cpu=process_time()-t))


class Memory(ORIGINAL):
    def __init__(self,role,state):
        super().__init__(role,state)
        self.phase = R.PhaseMemory(library,state['phase'])

    def state(self):
        return dict(super().state(),phase=self.phase.log.copy())

    def update(self,e,legal):
        super().update(e,legal)
        if e and e.get('samples'):
            self.phase.learn(e['samples'],legal)


class Select(Y.Select):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.samples = []
        u = super().step(j,x,q,prev,ref,limits)
        key,feedback = observe(x,q,prev,ref,self.m.actor.gain)
        v = self.mem.phase.command(key,feedback,u)
        if key is not None:
            self.samples.append(R.record(key,v[:5]+feedback).tolist())
        if self.choice:
            self.choice['samples'] = self.samples
        return v


@contextmanager
def course(a):
    with Y.course(a),patch.object(Y.J.C,'Motion',Select),patch.object(Y.J.G,'Movement',Select):
        yield


def run():
    global library
    s = _read(ROOT/'bank.json')
    assert s['protocol']==_hash(PLAN) and s['digest']==_hash(BANK)
    with np.load(BANK) as f:
        library = R.Library(f['rows'])
    with patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=('phase',),INDICES=_read(PLAN)['indices'],
              Memory=Memory,motor=lambda _:Y.motor('early'),context=course):
        G.run('phase',3)


def report():
    s = _read(ROOT/'phase.json')
    p = _read(PLAN)
    original = _read(B.ROOT/'prior.json')
    old = original['stats']['scores'][:len(p['indices'])]
    new = s['stats']['scores']
    changes = []
    for i in p['indices']:
        a,b = B.ROOT/f'prior-{i:02}.json.gz',ROOT/f'phase-{i:02}.json.gz'
        assert _hash(a)==original['files'][i] and _hash(b)==s['files'][i]
        for j,(u,v) in enumerate(zip(_read(a)['points'],_read(b)['points'])):
            t = next((t for t,(x,y) in enumerate(zip(u['actions'],v['actions'])) if x!=y),None)
            if t is None:
                continue
            k = next(k for k,w in enumerate(u['windows']) if w['t']+len(w['ticks'])>t)
            arrive = B.V.A.J.K.B.W.A.receipts.arrival
            assert arrive(u['events'],u['placements']['delivered'][k])==arrive(v['events'],v['placements']['delivered'][k])
            changes.append(dict(i=i,j=j,k=k,step=t-u['windows'][k]['t'],
                legal=[w['credit'][k]['legal'] for w in (u,v)]))
            break
    net = sum(r['legal'][1]-r['legal'][0] for r in changes)
    ok = bool(net>=2 and min(new)>0 and np.median(new)>=np.median(old) and sum(new)>=sum(old))
    print(old,new,net,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),report=_hash(ROOT/'phase.json'),
        bank=_hash(ROOT/'bank.json'),changes=changes,net=net,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
