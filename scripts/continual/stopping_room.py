"""CL1528. Stop in the available travel and learn through each exchange."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import flight_balance as pitch, paired_lift_prefix as source, motion_alternative as sim
from . import response_preload_feedback as third, arm_profile as response, local_pitch as active

ROOT = Path('artifacts/cl1528_stopping_room')
ROLES = ('base','guard','instant','reset','fixed','exchange')
STEP = pitch.STEP


def capacity(room):
    """Largest speed now with room for braking by four on the next write."""
    return np.minimum(8,np.minimum(room,(room+4)//2))


def safe(delta,u,origin):
    occupied = u+origin
    low = np.maximum(-34-u,-34-occupied)
    high = np.minimum(34-u,34-occupied)
    return np.clip(delta,-capacity(-low),capacity(high))


def cases(files):
    for label,name,loc in [('CL1502','cl1502_release_learning','online'),
                           ('CL1508','cl1508_release_learning','online'),
                           ('CL1519','cl1519_preload_play','base')]:
        rows = (json.loads(third.PREFIX.read_text())['rows'] if label=='CL1519' else
                json.loads(source.PREFIX.read_text())['panels'][label]['rows'])
        for g in range(4):
            path = ROOT.parent/name/f'{loc}-{g}.json.gz'
            files.append(path)
            source_rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
            for z,r in zip(source_rows,[r for r in rows if r['group']==g],strict=True):
                assert z['seed']==r['seed']
                yield label,r,z


class Session:
    """Context persists between offers except in the reset control."""
    def __init__(self,mode):
        self.mode = mode
        self.profile = response.Profile()
        self.body = None

    def begin(self):
        if self.mode=='reset':
            self.profile = response.Profile()
        self.body = active.state(self.profile)
        self.taps = np.zeros((3,8))
        self.last = None
        self.errors = []

    def read(self,encoder):
        if self.last is not None and self.taps.any():
            model = self.profile.model
            delta = encoder-self.last
            self.errors.append(abs(model.predict(self.taps)-delta))
            if self.mode!='fixed':
                model.update(self.taps,delta)
                self.profile.updates += 1
        self.last = encoder
        if self.mode in ('instant','exchange','reset'):
            w = active.state(self.profile)
            return [w[1],w[0],w[2]] if self.mode=='exchange' else w
        return self.body

    def accept(self,delta):
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = delta


def replay(session,r,z,model,follow):
    tape = np.array(r['commands'][0],float)
    original = tape.copy()
    origin = np.array(z['prefix']['origin'][1:4])/STEP
    np.testing.assert_array_equal(origin,r['params'][111:114])
    begin,end = r['start'],r['stop']
    trace = z['trace'][16:]
    session.begin()
    if session.mode=='base':
        np.testing.assert_allclose(session.body,z['local_body'],atol=1e-10)
    u = v = np.zeros(3)
    abrupt,guard,requests = [],[],[]
    for j in range(begin,len(trace)):
        # Evaluator computes a new encoder packet from already applied joint commands.
        # Supply only the quantized encoder to the motor and profile learner.
        q = sim.measured(np.asarray(r['params']),tape[:j])[-1,1:4]
        encoder = STEP*np.floor(q/STEP+.5)
        t = trace[j]
        if session.mode=='base':
            np.testing.assert_array_equal(encoder,t['encoder'])
        body = session.read(encoder)
        if j>=end:
            tape[j,1:4] = origin+u
            session.accept(np.zeros(3))
            continue
        spec = pitch.prepare(t,body,model,follow)
        delta = pitch.advance(spec,u[None],v[None],0.)[0]
        candidate = np.clip(np.clip(u+delta,-34,34)+origin,-34,34)-origin-u
        if session.mode=='base':
            step = candidate
        else:
            step = safe(delta,u,origin)
        if not np.array_equal(step,candidate):
            guard.append(j)
        if np.any(abs(step-v)>spec[-1]):
            abrupt.append(j)
        requests.append([j,*body,*delta,*step])
        session.accept(step*STEP)
        u,v = u+step,step
        tape[j,1:4] = origin+u
    if session.mode=='base':
        np.testing.assert_array_equal(tape,original)
    else:
        assert not abrupt
    assert abs(tape).max()<=34 and abs(tape[:,1:4]-origin).max()<=34
    assert abs(np.diff(tape,axis=0)).max()<=8
    return tape,dict(abrupt=abrupt,guard=guard,requests=requests,
           error=float(np.mean(session.errors)) if session.errors else None)


def evaluate(test,row,z,state,model,follow):
    from . import paired_lift
    tapes,logs = zip(*(replay(state[k],row,z,model,follow) for k in ROLES))
    hits = test(row['params'],np.stack(tapes))
    begin,end = row['start'],row['stop']
    data = {}
    for role,tape,h,log in zip(ROLES,tapes,hits,logs,strict=True):
        stats = paired_lift.motion(np.array(row['params']),tape,begin,end)
        run = int(np.cumprod((h[1:,0]>.05)&(h[1:,1]>=.045)).sum())
        data[role] = dict(hits=run,contacts=h[h[:,3]>0].tolist(),motion=stats,**log)
    return data


def summarize(rows,role):
    data = [r['arms'][role] for r in rows]
    ref = [r['arms']['base']['hits'] for r in rows]
    n = [d['hits'] for d in data]
    stats = {}
    for name in ('measured','issued'):
        values = [d['motion'][name] for d in data]
        stats[name] = dict(rapid=sum(s['rapid'] for s in values),turns=sum(s['reversals'] for s in values),
                          speed=float(np.mean([s['speed'] for s in values])),
                          jerk=float(np.mean([s['jerk_per_speed'] for s in values])))
    return dict(hits=sum(n),open=sum(x>0 for x in n),pairs=sum(x>=2 for x in n),
                first=sum(x for x,r in zip(n,rows) if r['offer']==0),
                costs=sum(max(0,a-b) for a,b in zip(ref,n)),saves=sum(max(0,b-a) for a,b in zip(ref,n)),
                abrupt=sum(len(d['abrupt']) for d in data),edits=sum(len(d['guard']) for d in data),
                hold=float(np.mean([d['motion']['hold_deg'] for d in data])),
                error=float(np.mean([d['error'] for d in data])),**stats)


def main():
    from . import paired_lift
    files = [Path(__file__),ROOT/'PROTOCOL.md',pitch.BASE,pitch.FOLLOW,source.PREFIX,third.PREFIX,
             response.PRIOR,pitch.fork.CONTACT,pitch.fork.sim.CPP]
    files += [Path(m.__file__) for m in (pitch,sim,response,active,source,third,paired_lift,pitch.fork)]
    panels = list(cases(files))
    model = json.loads(pitch.BASE.read_text())
    follow = json.loads(pitch.FOLLOW.read_text())['w']
    results = []
    with pitch.fork.runtime() as test:
        proof = pitch.fork.verify(test,[r for _,r,z in panels])
        for name,r,z in panels:
            if r['offer']==0:
                state = {k:Session(k) for k in ROLES}
            values = evaluate(test,r,z,state,model,follow)
            results.append(dict(panel=name,seed=r['seed'],g=r['group'],offer=r['offer'],level=z['level'],arms=values))
    summary = {}
    for key in ('CL1502','CL1508','CL1519','all'):
        rows = [r for r in results if r['panel']==key or key=='all']
        summary[key] = {k:summarize(rows,k) for k in ROLES}
        for k,s in summary[key].items():
            print(key,k,s['hits'],s['pairs'],s['costs'],s['abrupt'],s['measured']['rapid'],round(s['measured']['jerk']),flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(cpu=pitch.job.cpu(),summary=summary,proof=proof,rows=results,pins=source.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
