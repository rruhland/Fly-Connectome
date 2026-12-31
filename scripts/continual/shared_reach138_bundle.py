"""Practice-only joint fit across three optical outcomes and a common arm trajectory."""
from pathlib import Path
import ctypes as ct
from tempfile import TemporaryDirectory
import subprocess
import numpy as np

from . import shared_reach138_feedback as policy, shared_reach138_geometry as geometry
from .shared_reach138_cases import ROOT,read,prior

CPP = Path(__file__).with_suffix(".cpp").with_name("shared_reach138_response.cpp")
SIZE = 25
SCALE = np.array([.35,.35,.34,.33,.35,.019,.014,.017,.019,.019,2.,
                  .085,.10,.10,.10,.09,.013,.014,.014,.015,.015,1.8,.15,.32,.35])
I = np.eye(SIZE)


def engine(files,limits):
    files.update([CPP,Path(__file__),Path(geometry.__file__),Path(policy.__file__),policy.PLAN])
    response = geometry.fit.response
    files.add(Path(response.__file__))
    weights = np.array(read(response.FIT,files)["weights"])
    limits = np.ascontiguousarray(limits)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"response.so"
        subprocess.run(["g++","-O3","-ffast-math","-std=c++17","-fPIC","-shared",str(CPP),
                        "-o",str(path)],check=True)
        evaluate = ct.CDLL(str(path)).evaluate
    buf = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    evaluate.argtypes = [ct.c_int,ct.c_int,buf,buf,buf,buf,buf]
    evaluate.restype = None
    def delivered(x,z):
        assert len(z)%len(x)==0 and x.shape[1]==26 and z.shape[1]==23
        points = np.empty((len(z),35))
        evaluate(len(z),len(z)//len(x),np.ascontiguousarray(x),np.ascontiguousarray(z),
                 weights,limits,points)
        return points
    return delivered


def reading(x):
    # The earlier camera estimates remaining time after a bounce. A transport
    # delay and two further camera readings consume part of this interval.
    vz = x[:,5:6]
    duration = (np.sqrt(np.maximum(.01,vz*vz+19.62*(x[:,1:2]-.78)))-vz)/9.81
    return np.maximum(1.,np.rint(60.*x[:,2:3]-60.*duration+5.))


def scalar(x,y):
    return (x*y).sum(1,keepdims=True)


def practice(files,limits):
    delivered = engine(files,limits)
    arm,shift = prior.live.load(files).body
    cal = read(geometry.fit.ROOT/"pilot.json",files)["calibration"]
    impact = np.array(cal["impact"])

    def loss(x,u,start,front):
        # One parameter vector drives all three contact states.
        m = len(u)//len(x)
        a = np.repeat(x,m,axis=0)
        z = np.repeat(start,m,axis=0)+u*SCALE
        plan = np.clip(60.*a[:,2:3]+z[:,10:11],7.,39.)
        k = reading(a)
        sign = np.tile([0.,1.,-1.],len(z))[:,None]
        def trio(value):
            return np.repeat(value,3,axis=0)
        dz = sign*policy.SIGMA
        multiple = sign*trio(np.clip((plan-k-4.)/2.,0.,1.))
        base = trio(z[:,:11])
        curve = trio(z[:,11:22])*multiple
        c = np.column_stack((base,curve,trio(k)))
        t = np.clip(trio(plan)+curve[:,10:11],7.,39.)
        y = delivered(x,c)
        qa,qb,qc,qd,error,accel,clip = np.split(y,7,axis=1)
        frac = t%1.
        q = qb+frac*(qc-qb)
        pre = qb+(frac-.65)*np.where(frac<.65,qb-qa,qc-qb)
        post = qc+(frac-.35)*np.where(frac>.35,qd-qc,qc-qb)
        v = (post-pre)/1.3
        jerk = (qa-2.*qb+qc)*(1.-frac)+(qb-2.*qc+qd)*frac
        entry = trio(a[:,:6])
        dt = t/60.-entry[:,2:3]
        position = np.column_stack((entry[:,0],np.full(len(entry),-1.53),entry[:,1:2]+dz))
        speed = entry[:,3:]+dz*[0.,0.,2.78]
        acceleration = [0.,0.,-9.81]-.13*np.linalg.norm(speed,axis=1,keepdims=True)*speed
        ball = position+dt*(speed+.5*dt*acceleration)
        incoming = speed+dt*acceleration
        face,before,after = np.split(arm.pose(np.vstack((q,q-.5*v,q+.5*v))),3)
        direction = 1. if front else -1.
        normal = direction*face[:,3:]
        velocity = (after-before)*60.
        gap = ball-face[:,:3]-shift
        depth = scalar(gap,normal)
        radius = gap-depth*normal
        rho = np.linalg.norm(radius,axis=1,keepdims=True)
        def launch(r,n):
            push = scalar(velocity[:,:3],n)-direction*scalar(r,velocity[:,3:])
            return impact[0]*incoming+n*(impact[1]*push+impact[2]*scalar(n,incoming))
        out = launch(gap,normal)
        seconds = trio(z[:,22:23])
        travel = -np.expm1(-.54*seconds)/.54
        desired = np.column_stack((trio(z[:,23:]),.78+9.81*(seconds-travel)/.54))
        aim = (desired-ball)/travel
        above = face[:,2:3]+shift[2]-.76-.076*np.sqrt(np.maximum(0.,1.-normal[:,2:3]**2))
        duration = np.clip(-ball[:,1:2]/np.maximum(.6,out[:,1:2]),0.,1.)
        net = ball[:,2:3]+out[:,2:3]*duration-9.81*(-np.log1p(-.54*duration)/.54-duration)/.54
        leave = np.column_stack((launch(ball-before[:,:3]-shift,before[:,3:]*direction)-aim,
                                 launch(ball-after[:,:3]-shift,after[:,3:]*direction)-aim))
        cost = np.column_stack((
            (depth-.022)/.003,radius/.030,np.maximum(0.,rho-.046)/.004,
            (out-aim)/.195,leave/.42,
            np.minimum(0.,net-1.08)/.034,np.minimum(0.,out[:,1:2]-2.9)/.13,
            np.minimum(0.,normal[:,1:2]-.68)/.035,velocity[:,3:]/4.6,
            np.minimum(0.,above-.045)/.008,
            error/.028,jerk/.0036,np.maximum(0.,accel-.021)/.009,clip/.008))
        cost *= np.where(sign==0.,1.,.72)
        return np.column_stack((cost.reshape(len(z),-1),u[:,:11]*.65,u[:,11:22]*.76,
                                u[:,22:]*.75))

    def solve(x,code,front,steps=14):
        z = np.zeros((len(x),SIZE))
        start = np.column_stack((code,np.zeros_like(code),np.tile([.69,0.,.67],(len(x),1))))
        d = np.full((len(x),1,1),2.5)
        e = loss(x,z,start,front)
        original = np.sum(e**2,axis=1)
        for _ in range(steps):
            perturbed = (z[:,None]+.00018*I).reshape(-1,SIZE)
            J = (loss(x,perturbed,start,front).reshape(len(x),SIZE,-1)-e[:,None])/.00018
            change = np.linalg.solve(J@J.transpose(0,2,1)+d*I,J@e[:,:,None])[:,:,0]
            y = np.clip(z-change,-1.85,1.85)
            updated = loss(x,y,start,front)
            ok = np.sum(updated**2,1)<np.sum(e**2,1)
            z[ok],e[ok] = y[ok],updated[ok]
            d = np.clip(d*np.where(ok,.47,4.1)[:,None,None],.005,1.e7)
        score = np.sum(e*e,1)
        return np.column_stack(((start+SCALE*z)[:,:22],original,score))
    return solve
