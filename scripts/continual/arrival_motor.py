"""CL225. Direct path motor. Runtime imports only NumPy, the clock and path math."""
from pathlib import Path
import numpy as np
from . import arrival_clock as cam, path_condition as path

ROOT = Path('artifacts/cl225_path_games')
BANK = ROOT/'motor.npz'


class Motor:
    def __init__(self,online=True,model=BANK):
        with np.load(model,allow_pickle=False) as bank:
            self.params = dict(bank)
        self.online = online
        self.observer = cam.Memory()
        self.limits = self.params.pop('limits')
        self.observer.coef[:] = self.params.pop('coef')
        self.observer.cov[:] = self.params.pop('observer_cov')
        self.observer.n = int(self.params.pop('count'))
        self.pending = None

    def choose(self,packet,q,ref):
        f,x = cam.features(packet)
        forecast = self.observer.predict(f,x)
        width,height,t,vx,vy,vz = forecast
        obs = np.array([width,cam.PLANE,height]),np.array([vx,vy,vz]),t
        initial = np.r_[q[:5],ref[:5]]
        p = self.params
        dk = p['key']-path.key(*obs)
        dq = p['initial']-initial
        cost = (dk*dk).sum(1)+.15*(dq*dq).sum(1)+.60*(~p['stable'])
        j = int(np.argmin(cost))
        r = {k:a[j] for k,a in p.items()}
        r['r'] = r['r'][:int(r['length'])]
        loc,v,at = path.cross(*obs,r['x'][1])
        delta,extra = path.condition(r,loc,v,True)
        offset = np.clip(delta,-1.5*path.POSE_SCALE,1.5*path.POSE_SCALE)
        clock = np.clip(at-r['t']+extra,-.15,.15)
        u = path.adapt(r,offset,clock,initial[5:],self.limits)
        self.pending = f,x,[np.asarray(packet).copy()]
        return u,j,forecast

    def observe(self,packet):
        """Call starting with the tick after choose. Count absent packets as ticks."""
        if self.pending is None:
            return False
        f,x,track = self.pending
        track.append(None if packet is None else np.asarray(packet).copy())
        if packet is None:
            return False
        if packet[4]>=-.85 or packet[1]<=-1.44:
            self.pending = None
            return False
        if packet[1]>-1.34:
            return False
        label = cam.measurement(track)
        if label is None:
            return False
        if self.online:
            self.observer.observe(f,x,label[1])
        self.pending = None
        return True
