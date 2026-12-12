"""Map what earlier rescues can fix before committing to another action learner."""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from . import tt798_early_authority as E, tt771_residual_library as L
from .tt4_transfer_trial import _read,_write,_hash

A,M,C = E.A,E.M,E.C
ROOT = Path('artifacts/tt800_action_matrix')
PLAN = ROOT/'protocol.json'
PANELS = ('TT783','TT786')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    A.check()
    files = [Path(v.__file__) for v in (A,E,L,L.U.E,M,M.W,A.U.R,C)]
    files += [Path(__file__),E.PLAN,A.PLAN,A.S.PLAN,L.U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT788 lateral ordinary faults on TT783 and TT786 historical starts. One '
        'preceding legal ordinary return per fault where available in same game, nearest '
        'in TT669 optical coordinates at +6. Use only previous TT778 teacher corrections '
        'from distinct TT775 roots, thirteen that earned a real legal return. Add half the '
        'teacher drive difference beginning either +6 or +10, with normal TT788 readout '
        'on the attained body before adding the late residual. No selected teacher for the '
        'test shot. Rehearse all options to bound useful action coverage. This uses '
        'hindsight and supplies no policy. Report paired repairs and coexisting wins.',
        gate='Seek >=60% of actual faults both reproduced and rescued in rehearsal with '
        'an earlier action on each panel, >=90% baseline agreement overall. Prefer +10 '
        'to reduce practice cost if within two repairs of +6 pooled and clears same bar. '
        'Otherwise stop learning this particular bank.'))


def bank():
    lessons = [(v['i'],.5*diff) for v,_,_,_,diff in A.samples() if v['won']]
    assert len(lessons)==13
    return [i for i,d in lessons],np.stack([d for i,d in lessons])


def material(name):
    prior = {a['id'] for a in _read(C.PLAN)['deck']['assessment']}
    for i in range(24):
        z,g = E.game(name,i)
        assert g['points'][0]['card']['id'] not in prior
        if g['points'][0]['card']['exposure']!='lateral':
            continue
        group = []
        for j,p in enumerate(g['points']):
            for k,(w,v) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                if v['eligibility'].get('slow'):
                    continue
                key = A.T.L.key(w['ticks'][6]['x'])
                r = dict(panel=name,i=i,j=j,k=k,first=not k and not p['opening_count'],
                         paid=v['legal'],terminal=g['returns'])
                group.append((r,w,p['actions'][w['t']:w['t']+6],key))
        if not group or group[-1][0]['paid']:
            continue
        failed = group.pop()
        yield failed
        if group:
            yield min(group,key=lambda v:np.linalg.norm(v[-1]-failed[-1]))


def init():
    global motor
    A.U.init()
    motor = M.Motor()


def trial(item):
    w,tape,changes = item
    start = process_time()
    h = w['pre']+w['ticks'][:11]
    d = A.drive(motor,h)
    def move(delta):
        def actuate(j,x,q,prev,ref):
            if j<6:
                return np.array(tape[j])
            return motor.actor.act('optical',d[j]+delta[j],q,prev,ref,motor.limits)
        body = A.U.R.prepare(A.U.T.grader,h,motor.limits,actuate)
        last = motor.readout(C.Memory('carry'),h[-1]['x'],*body,d[10:])[0]
        return body,last
    def grade(body,drives):
        return A.U.E.grade(A.U.T.grader,drives,motor.actor.gain,*body,motor.limits[0])
    body,original = move(np.zeros_like(d))
    late = grade(body,np.concatenate([original[None],original+changes[:,10:]]))
    early = []
    for delta in changes:
        state,base = move(delta)
        early.append(grade(state,(base+delta[10:])[None])[0])
    return np.vstack([late,early]).tolist(),process_time()-start


def stats(rows):
    paid = np.array([r['paid'] for r in rows])
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    assert y.shape==(len(rows),27)
    result = dict(n=len(rows),faults=int(sum(~paid)),agree=int(sum(paid==y[:,0])),
                  matched=int(sum(~paid&~y[:,0])),controls=int(sum(paid&y[:,0])))
    for k,v in zip(('late','early'),np.split(y[:,1:],2,axis=1)):
        gain = v&~y[:,:1]&~paid[:,None]
        loss = ~v&y[:,:1]&paid[:,None]
        count = gain[~paid].sum(1)
        result[k] = dict(rescued=int(sum(count>0)),multiple=int(sum(count>1)),
                         gains=gain.sum(0).tolist(),losses=loss.sum(0).tolist(),
                         any_loss=int(sum(loss.any(1))),per_fault=count.tolist())
    return result


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    ids,delta = bank()
    cases = [v for name in PANELS for v in material(name)]
    prep = process_time()-start
    A.U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=init) as pool:
        result = pool.map(trial,[(w,tape,delta) for r,w,tape,q in cases],chunksize=2)
    rows = [dict(r,grades=g) for (r,w,tape,q),(g,_) in zip(cases,result,strict=True)]
    panels = {k:stats([r for r in rows if r['panel']==k]) for k in PANELS}
    s = stats(rows)
    def gate(k):
        return s['agree']>=.9*s['n'] and all(v[k]['rescued']>=.6*v['faults'] for v in panels.values())
    choice = None
    if gate('early'):
        choice = 'early'
    if gate('late') and (not choice or s['late']['rescued']>=s['early']['rescued']-2):
        choice = 'late'
    print(s,choice,[(k,v['late']['rescued'],v['early']['rescued']) for k,v in panels.items()])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),lessons=ids,panels=panels,pooled=s,
        rows=rows,choice=choice,prep=prep,cpu=sum(t for _,t in result)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
