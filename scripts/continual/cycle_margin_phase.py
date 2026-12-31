"""CL2027. Continuous phase upper bounds, within the periodic vertical model."""
from time import process_time
import numpy as np
from . import cycle_margin_flight as flight
from .cycle_margin_replay import model, unique, save

BINS = 64


def absolute(coef):
    """Triangle bound over the unrestricted box of rates and positive parts."""
    return 8.*abs(coef).sum()


def field(p,n,dt):
    """Speed and acceleration payoffs over segment zero. Seconds from tick .96."""
    rigid = p.copy()
    rigid[[130,135]] = 0.
    full = model.mapping(rigid,n)
    b = full[21::22].reshape(n,-1)
    velocity = np.broadcast_to(b[0],(len(dt),b.shape[1])).copy()
    accel = np.zeros_like(velocity)
    jerk = 0.
    for w,d,gain,*_ in p[128:138].reshape(2,5):
        a = np.array(flight.transition(w,d,1./30.)).reshape(2,2)
        force = np.array([0.,1.])-a[:,1]
        incomplete = np.zeros((2,b.shape[1]))
        for step in b:
            incomplete = a@incomplete+force[:,None]*step
        x0,v0 = np.linalg.solve(np.eye(2)-np.linalg.matrix_power(a,n),incomplete)
        u0 = v0-b[0]
        k = w*w+d*d
        aa,ab,ba,bb = flight.transition(w,d,dt[:,None])
        x = aa*x0+ab*u0
        u = ba*x0+bb*u0
        velocity += gain*u
        accel -= gain*(k*x+2.*d*u)
        # |cos|<=1, |sin|<=1, exp(-d t)<=1. Jerk of mode = 2dk x+(4d²-k)u.
        xmax = (1.+d/w)*absolute(x0)+absolute(u0)/w
        umax = k/w*absolute(x0)+(1.+d/w)*absolute(u0)
        jerk += abs(gain)*(2.*d*k*xmax+abs(4.*d*d-k)*umax)
    return velocity.reshape(len(dt),2,3,n),accel.reshape(len(dt),2,3,n),jerk


def bound(p,n):
    times = np.linspace(0.,1.,BINS+1)
    matrix,_,jerk = field(p,n,times/30.)
    peaks,rates = model.solve(matrix)
    error = jerk/(8.*(30.*BINS)**2)
    i = int(peaks.argmax())
    # Every window center is <=half a cell from a grid point. Both one-sided
    # speeds matter at a jump strictly inside a closed +/-10 ms interval.
    distances = abs((times[:,None]-times+.5)%1.-.5)
    near = distances<.30-.5/BINS-1.e-10
    robust = np.where(near,peaks,np.inf).min(axis=1).max()
    return dict(period=n,grid_max=peaks[i],phase=times[i],error=error,jerk=jerk,
                point_hi=peaks[i]+error,window_hi=robust,rates=rates[i],by_phase=peaks)


def main():
    start = process_time()
    result = {}
    for name in model.VARIANTS:
        result[name] = []
        for group,p in unique(name):
            rows = [bound(p,n) for n in model.PERIODS]
            for original,new in zip(group["results"],rows,strict=True):
                assert original["point"]<=new["point_hi"]+1.e-10
            result[name].append(dict(group,results=rows))
        print(name,round(process_time()-start,1),flush=True)
    save("phase.json.gz",dict(panels=result,cpu=process_time()-start,bins=BINS))


if __name__=="__main__":
    main()
