"""CL2091. Finite optical practice, outside the deployed readout."""
from pathlib import Path
import json
import numpy as np

from . import rally_action91 as player
from . import rally_action91_audit as review
from .rally_action91_audit import ROOT, AUDIT, trial, old, history
from .rally_shift82_practice import dot

BANK = ROOT/'skills.npz'
FIT = ROOT/'acquired.json'
FILES = {AUDIT, ROOT/'DRIVE.md', Path(__file__), Path(review.__file__), Path(player.__file__),
         old.TRANSFER, trial.PRACTICE, Path(old.__file__), Path(trial.__file__), Path(history.__file__),
         Path(trial.teacher.__file__), Path(player.vision.__file__), Path(player.response.__file__)}


def initial(rows, front):
    states, poses = [], []
    for s in rows:
        q = np.array(s['q'])
        if (abs(q[0,0])>.39 and q[0,2]>-.82)!=front:
            continue
        f = s['predicted']
        key, side = player.address(f,q[0],q[1]-q[0],front)
        if key[0] < -.075:
            continue
        states.extend((key,player.address(f,q[4],q[4]-q[3],front)[0]))
        if not s['won'] or not s['hit']:
            continue
        # Training histories end at the native contact frame, used for fitting only.
        end = player.reflect(q[-1],side)
        rate = end-player.reflect(q[-2],side)
        poses.append(np.r_[end+.5*rate,rate,len(q)-.5-f[2]*60.])
    return np.array(states), np.median(poses,axis=0)


def practice(arm, shift, limits, cap, keys, median, front):
    """Fitted shoulder, elbow and wrist travel, with a separate turn-time reserve."""
    lo, hi = limits[1:]
    f, initial = keys[:,:6],keys[:,6:11]
    nominal = np.r_[median,.65,0.,.74]
    scale = np.array([.81,.72,.66,.64,.71,.045,.033,.034,.044,.04,6.,.13,.33,.31])
    vmax = np.minimum(cap,[.045,.032,.042,.043,.045])
    entry = np.stack((f[:,0],np.full(len(keys),-1.53),f[:,1]),axis=1)
    inbound = f[:,3:6]
    acc = np.array([0.,0.,-9.81])-.13*np.linalg.norm(inbound,axis=1,keepdims=True)*inbound
    rate_limit = [.039,.027,.030,.039,.038]

    def error(z):
        n = len(z)//len(keys)
        def expand(x):
            return x if n==1 else np.repeat(x,n,axis=0)
        a = nominal + z*scale
        q,v,dt = a[:,:5],a[:,5:10],a[:,10:11]/60.
        t = (expand(f[:,2:3])+dt)*60.
        pose,next_pose = np.split(arm.pose(np.vstack([q,q+.01*v])),2)
        sign = np.sign(pose[:,4:5])
        normal = pose[:,3:]*sign
        blade = pose[:,:3]+shift
        velocity = expand(inbound)+dt*expand(acc)
        xyz = expand(entry)+dt*(expand(inbound)+.5*dt*expand(acc))
        gap = xyz-blade
        depth = dot(gap,normal)
        radius = gap-depth*normal
        motion = (next_pose-pose)*6000.
        # Velocity at the contact patch, including rotation away from the center.
        speed = dot(motion[:,:3],normal)-dot(gap,motion[:,3:])*sign
        leave = velocity*.90+normal*(1.84*speed-1.77*dot(normal,velocity))
        dur = a[:,11:12]
        travel = -np.expm1(-.54*dur)/.54
        aim = np.hstack((a[:,12:],.78+9.81*(dur-travel)/.54))
        exit_error = leave-(aim-xyz)/travel
        distance = np.clip(-xyz[:,1:2]/np.maximum(.60, leave[:,1:2]),0.,1.)
        net = xyz[:,2:3]+leave[:,2:3]*distance-9.81*(-np.log1p(-.54*distance)/.54-distance)/.54
        # The second read sees later measured joints but has only t-4 reads left.
        left = t-expand(keys[:,11:12])
        start = expand(initial)
        def debt(reserve):
            diff = q-reserve*v-start
            capacity = np.where(diff>0.,vmax[1],vmax[0])
            return np.maximum(0., abs(diff)-capacity*np.maximum(1.,left-reserve-[.28,1.1,.9,.3,.28]))
        path = np.hstack([q-3.*v,q+2.*v])
        excess = path-np.clip(path,np.tile(lo+.01,2),np.tile(hi-.01,2))
        gap_floor = blade[:,2:3]-.76-.076*np.sqrt(np.maximum(0.,1.-normal[:,2:3]**2))
        return np.hstack(((depth-.022)/.002, radius/.020,exit_error/.136, .66*z,
            excess/.005, debt(1.65)/.013, debt(3.)/.036,
            np.maximum(0.,abs(v)-rate_limit)/.0016,
            np.minimum(0.,normal[:,1:2]-.65)/.013, motion[:,3:]/3.7,
            np.minimum(0.,net-1.08)/.035, np.minimum(0.,leave[:,1:2]-2.82)/.09,
            np.minimum(0.,gap_floor-.044)/.009, np.minimum(0.,left-8.)/.27,
            np.maximum(0.,t-42.)/.44))

    z = np.zeros((len(keys),len(scale)))
    eye = np.eye(len(scale))
    damping = np.full((len(z),1,1),2.)
    for _ in range(22):
        e = error(z)
        probe = (z[:,None]+.0001*eye).reshape(-1,len(scale))
        j = (error(probe).reshape(len(z),len(scale),-1)-e[:,None])/.0001
        step = np.linalg.solve(j@j.transpose(0,2,1)+damping*eye,j@e[:,:,None])[:,:,0]
        candidate = np.clip(z-step,-1.56,1.56)
        better = np.sum(error(candidate)**2,1)<np.sum(e**2,1)
        z[better] = candidate[better]
        damping = np.clip(damping*np.where(better,.43,4.)[:,None,None],.001,1.e7)
    return (nominal+z*scale)[:,:11], np.sum(error(z)**2,1)


def run():
    files = FILES.copy()
    cap = np.array(json.loads(AUDIT.read_bytes())['cap'])
    arm, shift, limits = trial.ingredients(files)
    rows = [r['sample'] for r in history.read(old.TRANSFER)['rows'] if r['panel']=='training']
    assert len(rows)==190
    save, report = {}, []
    rng = np.random.default_rng(2091001)
    for front in (False,True):
        states, center = initial(rows, front)
        print('family',front,len(states),center,flush=True)
        # Continuous queue of positions and available time from the same prior arm.
        repeat = 36
        x = np.repeat(states,repeat,axis=0)
        jitter = rng.normal(size=x.shape)*[.045,.036,.022,.31,.32,.37,.088,.063,.068,.046,.069]
        jitter[::repeat] = 0.
        x += jitter
        t0 = np.repeat((np.arange(len(states))%2)*4.,repeat)
        keys = np.column_stack([x,t0])
        fits, costs = zip(*(practice(arm,shift,limits,cap,g,center,front)
                            for g in np.array_split(keys,len(keys)//128+1)),strict=True)
        codes, losses = np.vstack(fits), np.hstack(costs)
        assert np.isfinite(codes).all() and np.isfinite(losses).all()
        tail = str(int(front))
        x[:,2] -= t0/60.
        save.update({'k'+tail:x, 'z'+tail:codes, 'c'+tail:losses})
        report.append(dict(front=front,n=len(keys),center=center,cost=np.quantile(losses,[.1,.5,.9])))
        print(report[-1],history.cpu(),flush=True)
    with BANK.open('xb') as stream:
        np.savez_compressed(stream,**save)
    trial.save(FIT,files|{BANK},summary=report)


if __name__=='__main__':
    run()
