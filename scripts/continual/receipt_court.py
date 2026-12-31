"""CL2019. Counterfactual actuator simulations conditioned on earlier issued movement."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import body_mirror as motion, paddle_mirror as replay


def bank(files, prior="table"):
    from . import body_mirror_score as source
    data = source.previous.OUT
    files.update([Path(__file__),Path(replay.__file__),replay.SOURCE,Path(replay.court.__file__),
        replay.court.CPP, replay.court.CPP.with_name("sliding_impact.inc"),
        replay.court.CPP.with_name("fast_impact.cpp"),data,Path(source.__file__),
        Path(source.source.__file__),Path(motion.__file__)])
    fit = json.loads(gzip.decompress(data.read_bytes()))["acquired"]
    return motion.Curve(np.array(fit["response_"+prior])[:,:9], split=True)


def complete(model, tape):
    """One completed sequence of measured feedback. Its own clock is authoritative."""
    t,sent,q,u = tape
    if len(t)!=len(u)+1 or len(sent)!=len(u) or len(q)!=len(t) or np.any(q[0]):
        raise ValueError("missing beginning or end")
    episode = motion.Response(model,motion.ZERO,t[0])
    for at,ref,v,end in zip(sent,u,q[1:],t[1:],strict=True):
        episode.acknowledge(ref,at)
        episode.feedback(v,end)


def kernel(model,open_delay=0.,ack=.0075):
    """Return displacements, indexed by type of increment, pitch and elapsed reads."""
    if not (0.<=ack<=1./30. and -1.<=open_delay<=1.):
        raise ValueError("unsupported actuator clock")
    out = []
    for sign,delay in ((-1.,0.),(1.,0.),(1.,open_delay)):
        response = []
        for k in range(11):
            age = (k+1-delay)/motion.FPS-ack
            delta = (sign,)*3
            value = model.predict([(0.,delta)],age) if age>0 else motion.ZERO
            response.append(np.asarray(value)*sign)
        out.append(np.stack(response,axis=1))
    out = np.array(out)
    assert (out[:,:,-1]==out[:1,:,-1]).all()
    return out


class Actuator:
    """Inline finite step response with a common held gain after ten reads."""
    def __init__(self, kernels):
        x = np.asarray(kernels,float)
        if x.shape==(3,3,11):
            x = x[None]
        if (x.ndim!=4 or not len(x) or x.shape[1:]!=(3,3,11) or not np.isfinite(x).all()
                or not (x[:,:,:,-1]==x[:,:1,:,-1]).all()):
            raise ValueError("invalid response")
        self.kernels = x.copy()
        self.last = np.zeros((len(x),3))
        self.opening = np.full((len(x),3),True)
        self.ring = np.zeros((len(x),3,11))
        self.rows = np.arange(len(x))[:,None]
        self.axes = np.arange(3)
        self.j = 0

    def issue(self, pitch):
        v = np.asarray(pitch,float)
        if v.shape!=self.last.shape or not np.isfinite(v).all() or np.max(abs(v))>512.:
            raise ValueError("invalid pitch receipt")
        du = v-self.last
        self.last = v.copy()
        self.opening &= du>=0.
        kind = np.where(du<=0.,0,np.where(self.opening,2,1))
        step = self.kernels[self.rows,kind,self.axes]
        # All increments older than ten steps can remain accumulated in
        # the last cell. The final gain is tied for both signs and from rest.
        self.ring[:,:,:-1] = self.ring[:,:,1:]
        self.ring += du[:,:,None]*step
        self.j += 1
        return self.ring[:,:,0].copy()


class Court:
    """Evaluator only. The issued references are inputs. Nothing here is a policy."""
    def __init__(self, params, kernels):
        p = np.atleast_2d(params).copy()
        if p.shape[1]!=192 or np.any(p[:,106]):
            raise ValueError("do not double-count simulated settling")
        self.body = Actuator(np.broadcast_to(kernels,(len(p),3,3,11)))
        self.world = replay.Replay(p)
        self.start = self.world.start
        self.size = len(p)

    def advance(self, u, *, dense=False):
        v = np.asarray(u,dtype=float)
        if (v.ndim!=3 or len(v)!=self.size or v.shape[2]!=5 or not v.shape[1]
                or np.any(v[:,:,[0,4]]) or not np.isfinite(v).all() or abs(v).max()>512.):
            raise ValueError("expected a stationary pan and roll")
        y = np.stack([self.body.issue(a[:,1:4]) for a in v.transpose(1,0,2)],axis=1)
        result = self.world.play(y)
        if dense:
            return result
        final = result[:,:,-1].copy()
        c = replay.court
        final[:,:,c.LIFT:c.APPARENT+1] = result[:,:,:,c.LIFT:c.APPARENT+1].sum(axis=2)
        return final

    def step(self, command, *, dense=False):
        return self.advance(np.asarray(command)[:,None],dense=dense)[:,0]
