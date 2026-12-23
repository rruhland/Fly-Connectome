"""Describe ordinary drop exchanges after hold. No control or motor transport."""
import numpy as np


def peak_contributions(arm,first,last,dt):
    """Split observed vertical speed across axes using the paddle model.

    Telescope the height change in both joint orders to share nonlinear
    terms. These estimates sum to the measured interval's modeled speed.
    """
    changed = np.arange(5)[None,:]<np.arange(6)[:,None]
    paths = np.vstack((np.where(changed,last,first),np.where(changed,first,last)))
    z = arm.pose(paths)[:,2].reshape(2,6)
    return 500.*np.diff(z[0]-z[1])/dt


def lift_note(home,limits):
    """Short advisory for a normal desk pose, in the direction of the lift test."""
    room = np.rad2deg(np.asarray(home)[1:4]-np.asarray(limits)[1:4,0])
    i = int(np.argmin(room))
    name = ("Shoulder","Elbow","Wrist")[i]
    return f"{name} lift travel left {max(0.,room[i]):.1f}°" if room[i]<1.75 else ""


def flat_feedback(t,q,goals):
    """Time under sustained target change with no resolved encoder travel.

    Goals are degrees from the initial reference. Each goal starts at its
    sample and only contributes if a following read confirms the interval.
    This cannot distinguish loading, a joint stop and stale feedback.
    """
    span = np.degrees(np.ptp(q,axis=0))
    duration = np.zeros(5)
    longest = np.zeros(5)
    previous = np.zeros(5)
    for dt,goal in zip(np.diff(t),goals):
        sign = np.where(abs(goal)>=1.75,np.sign(goal),0.)
        duration = np.where(sign==previous,duration,0.)
        duration = np.where((sign!=0)&(.016<=dt)&(dt<=.055),duration+dt,0.)
        longest = np.maximum(longest,duration)
        previous = sign
    # Match the response threshold below. Two encoder counts of jitter
    # can easily span more than 0.13 degrees on a stationary joint.
    return [round(float(1000*d)) if d>=.15 and width<.25 else None
            for d,width in zip(longest,span,strict=True)]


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
    contributions = None
    if len(speed) and speed.max()>0:
        i = np.flatnonzero(valid)[np.argmax(speed)]
        contributions = peak_contributions(arm,q[i],q[i+2],t[i+2]-t[i]).round(1).tolist()
    result = dict(samples=len(t),span_ms=round(1000*(t[-1]-t[0])),
                peak_axes_mm_s=contributions,
                flat_feedback_ms=flat_feedback(t,q,goals),
                target_deg=np.max(abs(goals),axis=0).round(2).tolist(),
                travel_deg=np.rad2deg(np.ptp(q,axis=0)).round(2).tolist(),
                response_ms=delay,estimated_lift_mm=round(float(1000*np.max(z-z[0])),1),
                estimated_up_mm_s=round(max(0.,float(speed.max()))*1000) if len(speed) else None)
    written = [row for row in rows if row.get("wrote")]
    if written and all("output_caps_raw" in row for row in written):
        caps = np.array([row["output_caps_raw"][1:4] for row in written])
        result["pitch_cap_range_raw"] = [int(caps.min()),int(caps.max())]
    return result
