"""Describe ordinary drop exchanges after hold. No control or motor transport."""
import numpy as np


def motion_report(record,arm):
    """Separate reference changes, measured joint travel and modeled blade lift.

    Time the first resolved response in the direction of a goal change.
    A reversal, small change or short record can leave a joint unresolved.
    This measures elapsed sample time, including the write and readbacks.
    """
    active = record["active"]
    if active is None:
        return None
    rows = [r for r in record["exchanges"] if r["sampled"]>=active]
    if not rows:
        return None
    t = [r["sampled"] for r in rows]
    measured = [r["q"][:5] for r in rows]
    terminal = record.get("terminal_feedback")
    if terminal and terminal["sampled"]>t[-1]:
        t.append(terminal["sampled"])
        measured.append(terminal["q"][:5])
    t = np.asarray(t)
    q = np.asarray(measured)
    ref = np.array(rows[0]["ref"][:5])
    goals = np.rad2deg(np.array([r["issued"][:5] for r in rows])-ref)
    if (not np.all(np.isfinite(t)) or not np.all(np.isfinite(q)) or
            not np.all(np.isfinite(goals)) or np.any(np.diff(t)<=0)):
        raise ValueError("Invalid drop feedback")
    delay = []
    for j in range(5):
        stamps = np.flatnonzero(abs(goals[:,j])>=.25)
        lag = None
        if len(stamps):
            i = stamps[0]
            sign = np.sign(goals[i,j])
            travel = sign*np.rad2deg(q[:,j]-q[i,j])
            for k in range(i+1,len(q)-1):
                if (t[k+1]-t[k]>.055 or t[k]-t[k-1]>.055 or
                        goals[k-1,j]*sign<=0 or goals[k,j]*sign<=0):
                    break
                if min(travel[k:k+2])>=.25:
                    lag = round(1000*(t[k]-t[i]))
                    break
        delay.append(lag)
    z = arm.pose(q)[:,2]
    if not np.isfinite(z).all():
        raise ValueError("Invalid blade estimate")
    dt = np.diff(t)
    # Reject widely separated readings. A two-interval average attenuates
    # encoder quantization and gives a consistent window at 30 Hz.
    intervals = (.016<=dt)&(dt<=.055)
    valid = intervals[1:]&intervals[:-1]
    speed = (z[2:]-z[:-2])[valid]/(t[2:]-t[:-2])[valid]
    return dict(samples=len(t),span_ms=round(1000*(t[-1]-t[0])),
                target_deg=np.max(abs(goals),axis=0).round(2).tolist(),
                travel_deg=np.rad2deg(np.ptp(q,axis=0)).round(2).tolist(),
                response_ms=delay,estimated_lift_mm=round(float(1000*np.max(z-z[0])),1),
                estimated_up_mm_s=round(max(0.,float(speed.max()))*1000) if len(speed) else None)
