"""CL370. Turn a single measured velocity error into a motor update."""
from pathlib import Path
import numpy as np
from . import public_lesson as data,impulse_roll as geometry,lesson_capture as source
from .lesson_capture import ROOT,ANGLES,actor,digest,_read,_write

ROLES = ('frozen','mean','learned','reverse','wrist','geometry','sign','oracle')
BANK = ROOT/'update.json'


def weights(x,y,error):
    """Derivative of the CL369 readout with respect to visible velocity deficit."""
    x = (x-x.mean(0))/np.maximum(x.std(0),.005)
    scale = np.maximum(np.nanstd(error,axis=0),.005)
    e = np.nan_to_num((error-np.nanmean(error,axis=0))/scale)
    K = np.exp(-.5*((x[:,None]-x[None])**2).mean(2))+x@x.T/x.shape[1]+e@e.T/3
    W = np.linalg.solve(K+.22*np.eye(len(K)),y-y.mean(0))
    return (e.T@W)/(3*scale[:,None])


def bank():
    path = data.ROOT/'results.json.gz'
    d = _read(path)
    assert all(digest(p)==v for p,v in d['pins'].items())
    rows = [r for r in d['rows'] if r['teacher'] is not None]
    x,y,error = map(np.stack,zip(*[(r['feature'],r['teacher'][:10],r['public'] or [np.nan]*3) for r in rows]))
    files = [Path(__file__),path,ROOT/'PROTOCOL.md']
    return dict(matrix=weights(x,y,error).tolist(),n=len(rows),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


def update(matrix,error):
    z = error@matrix
    return z/max(1.,np.linalg.norm(z)/2.)


def read(arm,shift,matrix,history,position,sign):
    """Single lesson after the donor action. No future input or award needed."""
    v = data.measure(arm,shift,history)
    if v is None:
        return dict(error=None,z=[0.]*10,angle=0.)
    hit = data.optical.observation(arm,shift,history)
    t = hit['t']
    i = int(t)
    j,x = next((k,row[1]) for k,row in reversed(list(enumerate(history[:i+1])))
               if row[1] is not None and row[1][4]<-.85)
    incoming = data.optical.sensor.flight(x[3:],(t-j)/60)
    q = np.asarray(history[i][2])+(t-i)*np.subtract(history[i+1][2],history[i][2])
    angle = geometry.angle(arm,q,v-incoming)
    error = data.trial.goals(position,v,sign)[0][0]-v
    return dict(z=update(matrix,error).tolist(),error=error.tolist(),angle=angle)


def initial(player,row):
    r = row['req']
    _,x,q,ref = row['obs'][r['tick']]
    player.cue(dict(x=x,q=np.array(q),ref=np.array(ref)),r['sign'])
    assert player.clock==r['clock']
    return np.array(ref)


def lesson(player,shift,matrix,row):
    initial(player,row)
    r = row['req']
    t = r['tick']
    history = row['obs'][t:t+round(player.clock)+12]
    position = actor.fit.old.forecast.at_clock(player.f,player.clock)[0]
    return read(player.arm,shift,matrix,history,position,r['sign'])


def change(msg,role):
    # Joint changes in probe units and estimated wrist rotation in radians.
    z = np.asarray(msg['z'])
    if role=='learned':
        return z,0.
    if role=='wrist':
        return np.tile([0,0,0,0,1],2)*z,0.
    if role=='reverse':
        return -z,0.
    angle = msg['angle']
    return np.zeros(10),dict(frozen=0.,mean=0.,geometry=angle,sign=.12*np.sign(angle))[role]


def commands(player,ref,z,angle):
    limits = player.bank.limits
    q = player.aim.copy()
    q[4] -= angle
    nominal = ref.copy()
    stride,lo,hi = limits[:,:5]
    result = []
    for t in range(46):
        u = player.servo.step(None,nominal,q,player.rate,player.clock-t)[0] if t<np.ceil(player.clock+2) else np.zeros(5)
        nominal,c = actor.adjust(nominal,u,ref,limits,player.clock,t,z)
        ref = np.clip(ref+stride*c,lo,hi)
        result.append(c)
    return np.stack(result)


def options(player,row,msg,angle):
    ref = initial(player,row)
    out = []
    for role in ROLES:
        if role=='oracle':
            dz,roll = np.zeros(10),angle
        else:
            dz,roll = change(msg,role)
        z = player.mean if role=='mean' else player.z+dz
        out.append(commands(player,ref,z,roll))
    t = row['req']['tick']
    n = min(46,row['req'].get('recovery',t+46)-t,len(row['actions'])-t)
    np.testing.assert_array_equal(np.array(row['actions'][t:t+n])[:,:5],out[0][:n])
    return np.stack(out)


if __name__=='__main__':
    _write(BANK,bank())
