"""CL2007. A correction to a moving, known five-axis drive using public observations."""
from dataclasses import dataclass
import numpy as np

LENGTH=46
SPAN=16
AMPLITUDE=np.array([.045,.057,.066,.066,.090])


def eligible(k,packet):
    if k<6 or k>LENGTH-SPAN or packet is None:
        return False
    x=np.asarray(packet)
    return bool(x.shape==(6,) and np.isfinite(x).all() and x[4]<-1.
                and x[1]>-1.23 and x[1]+.15*x[4]<=-1.30)


def lobes():
    k=np.arange(SPAN)
    # Unit peaks separated by five reads. Pulses vanish by the 14th read.
    return np.maximum(1.-np.abs(np.array([3.,8.])[:,None]-k)/4.,0.)**2


PULSES=lobes()


def drive(nominal,k,side,z):
    if not (0<=k<=LENGTH-SPAN and abs(side)==1 and nominal.shape==(LENGTH,5)):
        raise ValueError("Invalid correction interval")
    sym=np.array([side,1.,1.,1.,side])
    d=(PULSES.T@np.asarray(z).reshape(-1,2,5))*AMPLITUDE*sym
    if not np.isfinite(d).all():
        raise ValueError("Invalid variation")
    out=np.broadcast_to(nominal,(len(d),LENGTH,5)).copy()
    out[:,k:k+SPAN]=np.clip(out[:,k:k+SPAN]+d,-.80,.80)
    return out


@dataclass(frozen=True)
class Sample:
    k: int
    side: int
    x: np.ndarray
    q: np.ndarray
    prior: np.ndarray
    ref: np.ndarray
    rates: np.ndarray


def observe(k,packet,q,prev,ref,tape,side):
    if eligible(k,packet):
        return Sample(k,side,np.asarray(packet),np.asarray(q[:5]),np.asarray(prev[:5]),
                      np.asarray(ref[:5]),np.asarray(tape[k:k+SPAN]))
    return None
