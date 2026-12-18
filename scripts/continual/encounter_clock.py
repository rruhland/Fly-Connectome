"""CL537. Infer encounters in a moving tool frame from a dated public stream."""
import numpy as np

G = np.array([0.,0.,-9.81])
WINDOW = 12


def predict(t,history,current,previous,period,age):
    """t and angular poses at delivery, with the sensor ages in ticks."""
    when = np.array([v[0] for v in history[-3:]])
    dt = (when-when[-1])/60.
    points = np.array([v[1][:3] for v in history[-3:]])-.5*dt[:,None]**2*G
    v,p = np.linalg.lstsq(np.column_stack((dt,np.ones(3))),points,rcond=None)[0]
    direction = current[3:]*(-1. if current[3:]@v>0 else 1.)
    gap = p-current[:3]
    if np.linalg.norm(gap)>.23 or gap@v>=0 or v@direction>-.25 or gap@direction<=0:
        return None
    dt = (t-when[-1])/60.
    pos = p+dt*(v+.5*G*dt)
    velocity = v+G*dt
    drift = (current[:3]-previous[:3])*60/period
    normal_rate = np.sign(direction@current[3:])*(current[3:]-previous[3:])*60/period
    def intercept(speed,rotation):
        r = pos-current[:3]-speed*age/60
        rel = velocity-speed
        a = direction+rotation*age/60
        tau = 0.
        for _ in range(3):
            n = a+rotation*tau
            d = r+tau*(rel+.5*G*tau)
            rate = -(n@(rel+G*tau)+rotation@d)
            tau = np.clip(tau+(n@d-.026)/max(.2,rate),0.,.2)
        d = r+tau*(rel+.5*G*tau)
        n = a+rotation*tau
        side = np.linalg.norm(d-n*(n@d)/(n@n))
        return float(60*tau),side
    still,_ = intercept(np.zeros(3),np.zeros(3))
    moving,side = intercept(drift,normal_rate)
    speed = -velocity@direction
    along = drift@direction
    crossing = abs((pos-current[:3])@normal_rate)
    x = np.clip([1.,moving/4,side/.08,speed/3,along,crossing,still-moving,
                 np.linalg.norm(velocity+direction*speed)/3],-3.,3.)
    return dict(still=still,moving=moving,x=x,axis=direction)


class Fit:
    def __init__(self):
        self.gram = np.eye(8)*8
        self.total = np.zeros((8,2))
        self.n = 0

    def read(self,event):
        dt,prob = event['x']@np.linalg.solve(self.gram,self.total)
        return float(max(0.,event['moving']+dt)),float(np.clip(.5+prob,0.,1.))

    def observe(self,event,offset,turned):
        x = event['x']
        self.gram += np.outer(x,x)
        self.total += np.outer(x,[offset-event['moving'],turned-.5])
        self.n += 1


def label(samples,axis):
    # Use the nearest measured position even if the optical track ends there.
    # Three-point minimum interpolation only uses neighboring valid readings.
    d = np.array([np.sum((x[:3]-center)**2) for _,x,center in samples])
    i = int(np.argmin(d))
    t = samples[i][0]
    if 0<i<len(d)-1:
        step = t-samples[i-1][0]
        second = d[i-1]+d[i+1]-2*d[i]
        if second>0 and samples[i+1][0]-t==step:
            t += .5*step*(d[i-1]-d[i+1])/second
    return float(t),any(x[3:]@axis>.25 for _,x,_ in samples)


def encounters(stream,period,age,delay):
    """Yield an observation window only after its last sample or public end."""
    pending = None
    history = []
    last = None
    for t,x,pose,aligned,baseline in stream:
        previous,last = last,pose
        stamp = t-delay
        if pending is not None and stamp>pending['stamp']+WINDOW:
            yield pending
            pending = None
        if x is None:
            history.clear()
            continue
        x = np.asarray(x)
        history = history[-2:]+[(stamp,x)]
        if pending is None and len(history)==3 and previous is not None:
            event = predict(t,history,pose,previous,period,age)
            if event is not None:
                pending = dict(t=t,stamp=stamp,event=event,samples=[],base=baseline)
        if pending is not None:
            pending['samples'].append((stamp,x,aligned[:3]))
    if pending is not None:
        yield pending
