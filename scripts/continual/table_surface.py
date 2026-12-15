"""CL259. Apply a scalar vertical restitution change at the early camera cue."""
import numpy as np
from . import recall_motor as motor


def sensitivity(packet,forecast):
    """Approximate change per unit of restitution, using the optical flight prior."""
    _,t = motor.cam.flight(packet)
    if t<=0:
        return np.zeros(6)
    vy,vz = packet[4:6]
    drag = .13*np.linalg.norm(packet[3:])
    speed = max(0.,-vz+(9.81+drag*vz)*t)
    flight = max(0.,forecast[2]-t)
    brake = .13*abs(vy)
    decay = np.exp(-brake*flight)
    return np.array([0.,speed*(1-decay)/brake,0.,0.,0.,speed*decay])


def action(player,h,delta):
    base,j,f = player.choose(h['x'],h['q'],h['ref'])
    derivative = sensitivity(h['x'],f)
    if delta==0:
        return base,j,f,derivative
    shifted = f+delta*derivative
    tape,src = motor.path.issue(player.params,shifted,np.r_[h['q'][:5],h['ref'][:5]],'metric',46)
    return tape,src,shifted,derivative
