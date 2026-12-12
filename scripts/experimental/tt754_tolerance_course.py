"""Learn the tolerable signed offset from actual awards during direct rolling play."""
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from scipy.special import expit
from . import tt753_native_allocation as N, tt747_report as J
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

H,L = N.H,N.L
G,M,T,C = J.G,J.M,J.T,J.C
ROOT = Path('artifacts/tt754_tolerance_course')
PLAN = ROOT/'protocol.json'
LEVELS = np.arange(42.,83.)
ROLES = ('frozen','carry','reset')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    N.check()
    src = N.ROOT/'summary.json'
    assert _read(src)['stats']['advance']
    files = [Path(__file__),Path(G.__file__),Path(T.__file__),Path(H.__file__),Path(L.__file__),
             H.MODEL,N.PLAN,src,G.PLAN,G.ROOT/'summary.json',C.ROOT/'summary.json']
    prior = _read(G.ROOT/'summary.json')['result']
    for i,h in enumerate(prior['files']):
        f = G.ROOT/f'rolling-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
    _write(PLAN,dict(deck=_read(G.PLAN)['deck'],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT595 closing starts in order. First 12 for pilot, then remainder only on gate. '
        'Actual TT747 rolling play, TT752 bounded correction if projected error is within '
        '7 mm of the inferred tolerance or greater. Gaussian prior on tolerance 62 +/- 8 mm, '
        'integer grid 42..82 mm. Use posterior median. Likelihood of success 0.05 + '
        '0.93*sigmoid((tolerance - effective error)/5 mm). Effective error is original '
        'downward error minus estimated vertical motion from the chosen command. Update '
        'on all awarded attempts including failures with downward error in [0,120] mm. '
        'Frozen, reset on arm failure and carried. Reuse complete native points only if '
        'all decisions and commands match, reconstruct credit and posterior in order. '
        'Require original first receipts matched. No hidden inputs, teacher or replay in policy. '
        'Historical cohort examined for trigger design and TT750 outcomes. No qualification.',
        gate='Extend after 12 if either carry or frozen earns >= rolling median and >=90% '
        'of rolling total with no extra zeros. Complete all roles on extension. For learning '
        'require higher median and total than reset, frozen, rolling and ordinary drive '
        'with <=2 immediate failures and changed decisions vs frozen. For fixed follow-up '
        'require higher median and total than rolling and ordinary with fewer than four zeros.'))


class Memory:
    def __init__(self,role,state=None):
        self.role = role
        self.logp = -.5*((LEVELS-62.)/8.)**2
        self.n = 0
        if state:
            self.logp[:] = state['logp']
            self.n = state['n']

    def state(self):
        return dict(logp=self.logp.tolist(),n=self.n)

    def cutoff(self):
        mass = np.cumsum(np.exp(self.logp))
        return int(LEVELS[np.searchsorted(mass,.5*mass[-1])])-7

    def update(self,e,legal):
        if not e or self.role=='frozen' or not 0<=e['miss']<=120:
            return
        p = .05+.93*expit((LEVELS-e['miss']+e['shift'])/5.)
        self.logp += np.log(p if legal else 1.-p)
        self.logp -= self.logp.max()
        self.n += 1


class Motor(H.Height):
    def readout(self,memory,x,q,prev,ref,d):
        h,t,path = self.predict(x,q,prev,ref,d)
        cutoff = memory.cutoff()
        action = -1000.*h>=cutoff
        shift = 0.
        if action:
            mat,b = L.system(self,t,path)
            u = L.bounded(mat,b)
            shift = -1000.*(mat@u)[2::6].mean()
            d = d+u.reshape(10,5)
        return d,dict(action=int(action),miss=float(-1000.*h),shift=float(shift),cutoff=cutoff)


class Player(G.Player):
    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
        if self.active is None and x is not None and x[4]<-.85 and self.clock.prior.age==0:
            self.active = dict(start=self.tick,expired=False)
            self.windows.append(dict(t=self.tick,memory=digest_json(self.memory.state()),
                                     pre=list(self.history),ticks=[]))
        a,v = self.active,u
        if a is not None:
            j = self.tick-a['start']
            if x is not None and x[4]>.85:
                a['expired'] = True
            if not a['expired']:
                if j<=10 and x is not None and x[4]<-.85:
                    a['drive'] = self.model.policy.read(j,x)[0]
                if j==10 and x is not None and x[4]<-.85:
                    a['drive'][10:],a['choice'] = self.model.readout(
                        self.memory,x,q,self.past,ref,a['drive'][10:])
                if j<20:
                    s = M.F.B.body(q,self.past,ref)
                    v = np.r_[np.clip(a['drive'][j]-self.model.actor.gain@s,-.8,.8),0.]
                else:
                    v = np.zeros(6)
                self.windows[-1]['ticks'].append(packet)
        self.history.append(packet)
        self.changed += int(max(abs(v-u))>=.025)
        self.past = q.copy()
        self.tick += 1
        self.extra_cpu += process_time()-start
        return v


def replay(pt,model,mem,audit=False):
    copy = Memory(mem.role,mem.state())
    result = deepcopy(pt)
    for w,c in zip(result['windows'],result['credit'],strict=True):
        assert w['t']==c['onset'] and len(w['pre'])==14
        if audit:
            assert w['memory']==digest_json(copy.state())
        w['memory'] = digest_json(copy.state())
        prev = w['pre'][-1]['q']
        e = None
        for j,v in enumerate(w['ticks']):
            x,q,ref = v['x'],v['q'],v['ref']
            if j<=10 and x is not None and x[4]<-.85:
                d = model.policy.read(j,x)[0]
                if j==10:
                    d[10:],e = model.readout(copy,x,q,prev,ref,d[10:])
            s = M.F.B.body(q,prev,ref)
            u = np.r_[np.clip(d[j]-model.actor.gain@s,-.8,.8),0.] if j<20 else np.zeros(6)
            if u.tolist()!=result['actions'][w['t']+j]:
                if audit:
                    raise ValueError((w['t'],j,'action'))
                return None
            prev = q
        if audit:
            assert c['eligibility']==e
        c['eligibility'] = e
        copy.update(e,c['legal'])
    return result,copy


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Player=Player,Memory=Memory)


def run(cmd,extend):
    p = T.check()
    if extend:
        assert _read(ROOT/'pilot.json')['extend']
    deck = p['deck']
    part = int(cmd) if cmd.isdigit() else None
    role = 'frozen' if part is not None else cmd
    assert role in ROLES
    M.A.S.C.worker([part if part is not None else ROLES.index(role)])
    model = Motor()
    mem = Memory(role)
    for i in range(part or 0,24 if extend else 12,4 if part is not None else 1):
        if role=='reset':
            mem = Memory(role)
        f = T.path(role,i)
        if f.exists():
            z = _read(f)
            assert z['complete'] and z['protocol']==_hash(PLAN) and z['start']==mem.state()
            mem = Memory(role,z['end'])
            continue
        start = process_time()
        src = G.ROOT/f'rolling-{i:02}.json.gz' if role=='frozen' else T.path('frozen',i)
        donor = _read(src)
        assert donor['complete'] and donor['protocol']==_hash(G.PLAN if role=='frozen' else PLAN)
        z = dict(protocol=_hash(PLAN),role=role,index=i,points=[],returns=0,complete=False,
                 start=mem.state(),source=_hash(src),reused=0)
        while not z['complete']:
            j = len(z['points'])
            card,shot = M.A.S.match.serve(deck,i,j)
            reused = None
            if j==z['reused'] and j<len(donor['points']):
                assert card==donor['points'][j]['card']
                reused = replay(donor['points'][j],model,mem)
            if reused is not None:
                pt,mem = reused
                z['reused'] += 1
            else:
                pt = T.point(card,shot,j,z['returns'],model,mem)
            assert pt['reason']!='timeout'
            z['points'].append(pt)
            z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'],end=mem.state())
            M.A.S.match.verify_stream(z,deck,i)
        z['cpu'] = process_time()-start
        _write(f,z)
        print(role,i,z['returns'],z['reused'],mem.n,mem.cutoff(),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with M.context(),C.context(),context():
            run(sys.argv[1],sys.argv[2:] == ['extend'])
