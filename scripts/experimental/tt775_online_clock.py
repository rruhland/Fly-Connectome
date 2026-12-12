"""Learn optical arrival lag online in actual games, preserving exact donor trajectories."""
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt768_slow_games as G, tt774_optical_lag as H
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

P,T,S,B,R = G.P,G.T,G.S,G.B,G.R
ROOT = Path('artifacts/tt775_online_clock')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','reset','positive','analytic')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    G.L.check()
    src = H.ROOT/'summary.json'
    assert _read(src)['advance']
    files = [Path(__file__),Path(G.__file__),Path(H.__file__),Path(P.__file__),Path(T.__file__),
             H.PLAN,src,G.PLAN,B.PLAN,G.L.D.BANK,G.L.D.ROOT/'fit.json',P.H.MODEL]
    for root,role in ((G.ROOT,'field'),(B.ROOT,'frozen')):
        f = root/'summary.json'
        files.append(f)
        old = _read(f)
        digests = old['files'] if role=='field' else old['results'][role]['files']
        for i,digest in enumerate(digests):
            f = root/f'{role}-{i:02}.json.gz'
            assert _hash(f)==digest
            files.append(f)
    _write(PLAN,dict(deck=_read(G.PLAN)['deck'],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT615 in order. Start empty for every role. On cue +6 use TT774 '
        'clock to recruit TT767 field exactly when predicted arrival reaches or exceeds the '
        '20-command budget. No other action changes from TT768. Update after actual native '
        'award using first inbound camera sight past -1.30. Carry, reset at streak, positive '
        'only and analytic no update. Compare TT768 fixed trigger, TT756 and TT710. Reuse '
        'complete games only for exact joint windows with identical activation and evidence '
        'of prior public inputs, immutable same outside policy and same assignment. Store '
        'a content reference plus causal log. Rerun all divergent games in full. No fresh '
        'qualification. Historical arms and TT774 screening already seen.',
        gate='Seek carry higher median and total than reset and analytic, <=1 zero, net '
        'first-difference gain vs reset and >=99% replies. For mistake credit require '
        'net first-difference gain and higher total vs positive. Compare fixed gate and '
        'timing error separately. All 24 per role, no early truncation.'))


class Memory(H.Clock):
    def cutoff(self):
        return 55

    def update(self,e,legal):
        if e is not None and e['clock'] is not None:
            v = e['clock']
            super().update(v['x'],v['target'],legal)


class Motion:
    def __init__(self,m,mem):
        self.m,self.mem = m,mem
        self.slow = self.clock = self.choice = None

    def step(self,j,x,q,prev,ref,limits):
        if j==6 and x is not None and x[4]<-.85:
            pred,use = self.mem.predict(x)
            self.clock = dict(x=list(x),pred=pred,use=use,target=None)
            if use:
                self.slow = G.L.Slow(self.m)
        if self.clock is not None and self.clock['target'] is None:
            value = H.target(j,x)
            if value is not None:
                self.clock['target'] = float(value)
        if self.slow:
            u = self.slow.command(j,x,q,prev,ref,limits)
            self.choice = dict(slow=True,release=self.slow.release,clock=self.clock)
            return u
        if j<=10 and x is not None and x[4]<-.85:
            self.d = self.m.policy.read(j,x)[0]
            if j==10:
                self.d[10:],e = self.m.readout(self.mem,x,q,prev,ref,self.d[10:])
                self.choice = dict(e,clock=self.clock)
        if j>=20:
            return np.zeros(6)
        return self.m.actor.act('optical',self.d[j],q,prev,ref,limits)


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def source(role,i):
    if role=='field':
        return G.ROOT/f'field-{i:02}.json.gz'
    if role=='frozen':
        return B.ROOT/f'frozen-{i:02}.json.gz'
    return path(role,i)


def resolve(role,i):
    f = source(role,i)
    z = _read(f)
    assert z['complete'] and z['index']==i
    if role in ROLES:
        assert z['role']==role and z['protocol']==_hash(PLAN)
        if z['donor']:
            f = source(z['donor'],i)
            assert _hash(f)==z['source']
            z = _read(f)
            assert 'points' in z and z['returns']==_read(path(role,i))['returns']
    return f,z


def verify(z,m,mem,live=False):
    # Neither a failed donor trial nor its speculative updates touch the learner.
    copy = Memory(mem.role,mem.state())
    trace = []
    for j,pt in enumerate(z['points']):
        for k,(w,c,out) in enumerate(zip(pt['windows'],pt['credit'],rally_outcomes(pt['events']),strict=True)):
            assert w['t']==c['onset'] and out['reward']==float(c['legal'])
            digest = digest_json(copy.state())
            if live:
                assert w['memory']==digest
            prev = np.array(w['pre'][-1]['q'])
            move = Motion(m,copy)
            for t,v in enumerate(w['ticks']):
                q = np.array(v['q'])
                u = move.step(t,v['x'],q,prev,np.array(v['ref']),m.limits)
                if u.tolist()!=pt['actions'][w['t']+t]:
                    if live:
                        raise ValueError((j,k,t,'action mismatch'))
                    return None
                prev = q
            choice = move.choice
            assert choice is not None
            if live:
                assert choice==c['eligibility']
            if bool(choice.get('slow'))!=bool(c['eligibility'].get('slow')):
                return None
            trace.append(dict(j=j,k=k,digest=digest,clock=choice['clock'],legal=c['legal']))
            copy.update(choice,c['legal'])
    return copy,trace


def run(role):
    p = T.check()
    assert role in ROLES
    deck = p['deck']
    S.C.worker([ROLES.index(role)])
    S.M.WORLD[0][0].max_steps = 1000000
    model = G.L.D.Field()
    mem = Memory(role)
    for i in range(24):
        if role=='reset':
            mem = Memory(role)
        f = path(role,i)
        if f.exists():
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['complete'] and z['start']==mem.state()
            mem = Memory(role,z['end'])
            continue
        start = process_time()
        z = dict(protocol=_hash(PLAN),role=role,index=i,start=mem.state(),donor=None)
        for donor in ('field','frozen',*ROLES[:ROLES.index(role)]):
            src = source(donor,i)
            if not src.is_file():
                continue
            old = _read(src)
            if donor in ROLES and old['donor']:
                continue
            assert old['complete'] and old['index']==i
            hit = verify(old,model,mem)
            if hit is not None:
                mem,trace = hit
                z.update(donor=donor,source=_hash(src),returns=old['returns'],complete=True)
                assert S.match.verify_stream(old,deck,i)==z['returns']
                break
        if z['donor'] is None:
            z.update(points=[],complete=False,returns=0)
            while not z['complete']:
                j = len(z['points'])
                card,shot = S.match.serve(deck,i,j)
                pt = T.point(card,shot,j,z['returns'],model,mem)
                assert pt['reason']!='timeout'
                z['points'].append(pt)
                z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'])
                S.match.verify_stream(z,deck,i)
            copy,trace = verify(z,model,Memory(role,z['start']),True)
            assert copy.state()==mem.state()
        z.update(end=mem.state(),trace=trace,cpu=process_time()-start)
        _write(f,z)
        print(role,i,z['returns'],z['donor'],mem.n,round(z['cpu'],1),flush=True)


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Player=G.Player,Memory=Memory)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with P.M.context(),P.C.context(),context(),patch.object(G,'Movement',Motion):
            run(cmd)
