"""CL1880. Public projections and joint directions for intervention tests."""
import numpy as np

ROLES = ("base","reach","mirror","late","late_mirror","position","angle","reverse","stationary","delayed")
DEPTH = np.array([3.,-2.,-1.])
ANGLE = np.full(3,-1.5)


def offset(shaft,seconds,still=False):
    if not shaft:
        return None
    return shaft["y"]+(0. if still else shaft["vy"]*seconds)


def direction(y):
    return 0. if y is None or abs(y)<.06 else float(np.sign(y))


def probes(frames,start,clock):
    """First alert per channel. A future entry never enables an earlier write."""
    fired = {}
    adjustments = np.zeros((len(ROLES),len(frames),3))
    for j,t in enumerate(frames):
        c,e,obs = t["choice"],t["effect"],t["obs"]
        a = obs.get("shaft")
        r = e["request"]
        if e["n"]==1 and e["ratio"] is not None and r and c["ratio"]>.71 and c["originalH"]>-.5:
            period = -60.*r["incoming"]/9.81
            if period>=8:
                lead = max(0.,r["time"]-(obs["now"]+.5))+min(period,12.)/30
                for name in ("angle","stationary"):
                    y = offset(a,lead,name=="stationary")
                    if direction(y):
                        fired.setdefault(name,(j,y))
        if c["originalH"]>-.5 and (start is None or j<start):
            for name,sign in (("angle",1.),("reverse",-1.),("stationary",1.)):
                cause = "angle" if name=="reverse" else name
                if cause in fired:
                    adjustments[ROLES.index(name),j] = sign*direction(fired[cause][1])*ANGLE
        if start is None or j<start:
            continue
        phase,period,_ = clock[j-start]
        remain = max(0.,1.-phase)
        if j==start:
            for name in ("reach","position"):
                y = offset(a,remain*period/30,name=="position")
                if direction(y):
                    fired[name] = (j,y)
        if e["n"]==2 and "revised" not in fired:
            y = offset(a,remain*period/30)
            fired["revised"] = (j,y)
            if direction(y):
                fired["late"] = (j,y)
        for name,cause,lever in (("reach","reach",DEPTH),("mirror","reach",-DEPTH),
                                 ("position","position",DEPTH),("late","late",DEPTH),
                                 ("late_mirror","late",-DEPTH),("delayed","angle",ANGLE)):
            if cause in fired:
                adjustments[ROLES.index(name),j] = min(1.,remain)*direction(fired[cause][1])*lever
    return fired,adjustments


def control(x,frames,start,clock):
    fired,changes = probes(frames,start,clock)
    out = np.repeat(x[None],len(ROLES),axis=0)
    out[:,:,2::11] += changes
    return fired,out
