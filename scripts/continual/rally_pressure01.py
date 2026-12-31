"""CL2101. Learn signed danger, incoming correction and achieved motion from earlier returns."""
import numpy as np

from . import rally_contact94 as eye

K = 8
ROLL = -.7367
SCALE = np.array([.033,.049,.040,.35,.58,.70])


def signs(sign):
    return np.array([sign,1.,1.,1.,sign]),np.array([sign,1.,1.,sign,1.,1.])


def crossing(packet,clock):
    if packet is None or packet[4]>=-1.25 or not -1.40<packet[1]<.45:
        return False
    return True


def read(body,public,k):
    if k>=len(public["x"]):
        return None
    return eye.read(body,public["f"],public["x"],public["q"],public["ref"],k)


def pulse(body,bank,s):
    key,sign=eye.key(body,s)
    v=bank.predict(key)
    axes,flip=signs(sign)
    d=v[:2]*[sign,1.]
    flight=s["g"]+np.clip(v[2:8],-2.,2.)*SCALE*flip
    return d,flight


def observe(body,bank,s,target):
    if target is None or s is None:
        return 0
    key,sign=eye.key(body,s)
    delta=(target["f"]-s["g"])*signs(sign)[1]/SCALE
    value=np.r_[np.clip(target["error"]*[sign,1.],-.205,.205),np.clip(delta,-2.,2.)]
    bank.add(key,value)
    return 1


def pose(side,q):
    return (np.asarray(q)-[0.,0.,0.,0.,ROLL])*signs(side)[0]+[0.,0.,0.,0.,ROLL]


def lateral(s,f):
    # Forecast sign is unreliable on a close reach across the central axis.
    front = s["q"][2]+2*s["dq"][2]>-.76
    x = s["q"][0] if front else f[0]
    return (-1. if x<0. else 1.),front


def key(s,f):
    sign,front=lateral(s,f)
    q=s["q"]; dq=s["dq"]
    original=q+np.array([.6,1.8,1.35,.7,.5])*dq
    anchor=pose(sign,original)
    arrival=np.asarray(f)*signs(sign)[1]
    arrival[2]-=s["k"]/60.
    return np.r_[arrival,anchor],sign,front


def interpolate(q,t):
    k=int(np.clip(t,0.,len(q)-2))
    return q[k]+(t-k)*(q[k+1]-q[k])


def observed(target,public):
    t=target["contact"]
    q=public["q"]
    center=interpolate(q,t)
    speed=(interpolate(q,t+.75)-interpolate(q,t-.75))/1.5
    return np.r_[center,speed,t-60.*target["f"][2]]


def outgoing(obs,t):
    for k,o in enumerate(obs):
        x=o[1]
        if x is None or k<t or x[4]<1. or x[1]>-.42:
            continue
        v=np.array(x[3:])
        dt=min((k-t)/60.,.24)
        return v-dt*([0.,0.,-9.81]-.13*np.linalg.norm(v)*v)
    return None
