"""CL1806. Online event likelihoods over pitch movement and peer coordination."""
import numpy as np

SIZE = (6,4,2,3,3)
DOMAINS = ('desk','table','bounce')
ROLES = ('pooled','separate','motion','joint','reset','fixed','no_axis','no_peer','wrong')


def observations(delta, change, lead):
    """Return only opportunities already visible at the present read, units of counts."""
    if np.shape([delta,change,lead])!=(3,3) or not np.isfinite([delta,change,lead]).all():
        raise ValueError('Need three pitch movements, command changes and relative gaps')
    for axis,speed in enumerate(delta):
        if abs(speed)<2:
            continue
        sign = 1 if speed>0 else -1
        peer = [v*sign for i,v in enumerate(delta) if i!=axis]
        relation = int(min(peer)<=-2)+2*int(max(peer)>=2)
        away = int(change[axis]*sign>.5)-int(change[axis]*sign<-.5)
        extent = lead[axis]*sign
        travel = int(extent>0)+int(extent>abs(speed))
        yield axis,sign,(2*axis+int(sign>0),relation,int(abs(speed)>=4),away+1,travel)


class Bank:
    def __init__(self):
        self.rate = [0,0]
        self.bins = [[[0,0] for _ in range(k)] for k in SIZE]

    def add(self,features,y):
        self.rate[y] += 1
        for c,x in zip(self.bins,features,strict=True):
            c[x][y] += 1

    def ratio(self,k,x):
        a,b = self.rate
        p,q = self.bins[k][x]
        return ((q+.5)/(b+SIZE[k]*.5))/((p+.5)/(a+SIZE[k]*.5))


def risk(role,x,pooled,single,reset,fixed):
    """Motion and joint denote the shared part. Specialized roles use diagnostic labels."""
    if role not in ROLES:
        raise ValueError(role)
    src = dict(reset=reset,fixed=fixed,pooled=pooled).get(role,single)
    a,b = src.rate
    odds = (b+.5)/(a+.5)
    for k,t in enumerate(x):
        if (role=='no_axis' and k==0) or (role=='no_peer' and k==1):
            continue
        if k==0 and role=='wrong':
            t = (t+2)%6
        use = (role=='joint' and not k) or (role=='motion' and k)
        odds *= (pooled if use else src).ratio(k,t)
    return odds/(1.+odds)


class Memory:
    def __init__(self):
        self.pooled = Bank()
        self.bank = {k:Bank() for k in DOMAINS}
        self.fixed = {k:Bank() for k in DOMAINS}

    def start(self,domain,practice):
        self.domain = domain
        self.practice = practice
        self.reset = Bank()
        self.previous = self.origin = None
        self.goal = np.zeros(3)
        self.pending = []

    def read(self,q):
        q = np.asarray(q,float)
        if q.shape!=(3,) or not np.isfinite(q).all():
            raise ValueError('Need all three encoder readings')
        if self.previous is None:
            self.origin = self.previous = q.copy()
        self.delta = np.rint(q-self.previous)
        completed = []
        for axis,sign,x,r in self.pending:
            event = int(self.delta[axis]*sign<=-2)
            for m in (self.pooled,self.bank[self.domain],self.reset):
                m.add(x,event)
            if self.practice:
                self.fixed[self.domain].add(x,event)
            completed.append(dict(**r,event=event,received=int(self.delta[axis])))
        self.previous = q.copy()
        self.pending = []
        return completed

    def forecast(self,change):
        change = np.asarray(change,float)
        goal = self.goal+change
        past = self.bank[self.domain]
        inputs = (self.pooled,past,self.reset,self.fixed[self.domain])
        if self.pending:
            raise ValueError('Need next receipt')
        for a,s,x in observations(self.delta,change,goal-self.previous+self.origin):
            pred = {r:risk(r,x,*inputs) for r in ROLES}
            r = dict(axis=a,previous=int(self.delta[a]),features=x,n=sum(past.rate),
                     held=bool((change==0).all()),p=pred)
            self.pending.append((a,s,x,r))
        self.goal = goal
