"""CL582. Learn a direct rate variation and its effect on the next public cue."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import rolling_mode as roster,body_revision as regression
from .rolling_mode import fresh,job,base,game,replay,digest,_read,_write,ALLOCATION

ROOT = Path('artifacts/cl582_return_pace')
ROLES = ('online','random','faster','slower')
PATH = ROOT/'practice.npz'
TRACE = ROOT/'practice.json'


def direction(outcomes):
    index = np.flatnonzero([r['hit'] for r in outcomes])
    if len(index)<4 or index[0]!=0:
        return None
    teacher = regression.teacher
    x = teacher.DESIGN[index]
    y = np.stack([teacher.effect(outcomes[i]) for i in index])
    slope = np.linalg.solve(x.T@x+.25*np.eye(10),x.T@(y-y[0]))
    v = np.array(outcomes[0]['exit'])
    goal = np.r_[.25*v/np.linalg.norm(v),0.]/teacher.UNITS
    z = slope@np.linalg.solve(slope.T@slope+.25*np.eye(4),goal)
    return z/max(1.,np.linalg.norm(z))


def practice():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',ALLOCATION,*job.prior.WARM}
    files.update(Path(m.__file__) for m in (regression,regression.teacher,regression.worker,
                 job,job.prior,base.motor,regression.worker.native))
    held = set(map(int,_read(ALLOCATION)['deck']['fingerprints']))
    for path in job.prior.WARM:
        assert not any(p['card']['id'] in held for g in _read(path)['games'] for p in g['points'])
    pairs = []
    for item in regression.prepare(files):
        assert item['row']['id'] not in held
        z = direction(item['row']['outcomes'])
        if z is not None:
            pairs.append((item['features'][1],z))
    x,y = map(np.stack,zip(*pairs))
    samples = job.prior.examples(game.game.motor.Motor(False).observer)
    f,a,won = map(np.asarray,zip(*samples))
    np.savez_compressed(PATH,features=x,changes=y,prior=f,success=won)
    files.add(PATH)
    _write(TRACE,dict(samples=len(f),pairs=len(x),cpu=process_time()-start,
                     pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))
    print(len(x),len(f),won.mean())


class Credit:
    def __init__(self,cues,won):
        self.cues,self.won = cues,won
        self.mean = float(won.mean())
        self.speed = np.linalg.norm(cues[:,3:],axis=1)
        self.matrix = np.eye(3)
        self.target = np.zeros(3)
        self.count = 0

    def predict(self,f):
        cost = np.square((self.cues-f)/base.motor.SCALE[:6]).sum(1)
        idx = np.argsort(cost,kind='stable')[:24]
        w = np.exp(-.5*(cost[idx]-cost[idx[0]]))
        return float((w@self.won[idx]+self.mean)/(1.+w.sum()))

    def key(self,f,p):
        speed = (np.linalg.norm(f[3:])-self.speed.mean())/max(.1,self.speed.std())
        return np.array([1.,np.clip(speed,-2.,2.),2*p-1])

    def write(self,key,p,dose,next_p):
        value = 0. if next_p is None else .5+.5*next_p
        residual = value-p*(.5+.5*self.mean)
        action = dose*key
        self.matrix += np.outer(action,action)
        self.target += action*residual
        self.count += 1

    def shift(self,key):
        return float(.5*np.tanh(4*key@np.linalg.solve(self.matrix,self.target)))


def draw(start,attempt):
    return float(np.random.default_rng([582,start,attempt]).choice([-.5,.5]))


class Player(job.Player):
    def __init__(self,role,train):
        super().__init__('online',train)
        self.arm_role = role
        with np.load(PATH) as data:
            self.mapping = regression.Ridge(data['features'],data['changes'])
            self.credit = Credit(data['prior'],data['success'])
        self.link = None
        self.start = -1

    def finish(self,next_p):
        if self.link is not None:
            if self.arm_role=='online':
                self.credit.write(*self.link,next_p)
            self.link = None

    def resolve(self,won):
        if not won:
            self.finish(None)
        super().resolve(won)

    def cue(self,h,sign):
        super().cue(h,sign)
        p = self.credit.predict(self.f)
        self.finish(p)
        key = self.credit.key(self.f,p)
        change = self.credit.shift(key)
        random = draw(self.start,self.attempt)
        dose = dict(online=random+change,random=random,faster=1.,slower=-1.)[self.arm_role]
        self.when = round(self.clock)-14
        if not job.revise.K<=self.when<=32:
            dose = 0.
        self.attempt += 1
        self.link = (key,p,dose)
        self.entry['pace'] = dict(p=p,dose=dose,shift=change,n=self.credit.count,when=self.when)
        self.obs = []

    def command(self,x,q,ref):
        u = super().command(x,q,ref)
        t = len(self.track)-1
        if t<=self.when:
            self.obs.append((None,x,q.copy(),ref.copy()))
        dose = self.entry['pace']['dose']
        if t!=self.when or not dose:
            return u
        limits = self.bank.limits
        features = regression.feature(self.f,self.key[-1],self.commands,self.obs,limits)[1]
        z = self.mapping.read(features)
        z *= dose/max(1.,np.linalg.norm(z))
        self.commands = regression.teacher.movement(self.commands,self.clock,limits[0,:5],z[None])[1]
        self.entry['pace']['coeff'] = z.tolist()
        return self.commands[t]


class Rally(job.Rally):
    def __init__(self,role,train):
        self.player = Player(role,train)

    def begin(self,sign):
        super().begin(sign)
        self.player.start += 1
        self.player.attempt = 0

    def point(self):
        self.player.finish(self.player.credit.mean)
        super().point()


@contextmanager
def context():
    assert all(digest(k)==v for k,v in _read(TRACE)['pins'].items())
    write = base._write
    def save(path,d):
        for f in (Path(__file__),PATH,TRACE,Path(regression.__file__),Path(regression.teacher.__file__),
                  Path(regression.worker.__file__),Path(roster.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,d)
    with patch.multiple(fresh,ROOT=ROOT,ROLES=ROLES,ALLOCATION=ALLOCATION,build=Rally),patch.object(
            base,'_write',save),fresh.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if sys.argv[1]=='practice':
        practice()
    else:
        slot = int(sys.argv[1])
        with context():
            (game.run if slot<4 else replay.run)(slot%4)
