"""CL291. Train a finite waiting time and an ordinary joint reference."""
import numpy as np


def fit(bank,experience):
    goals = np.array([v['goal'][:5] for v in bank if 'goal' in v])
    late = [t for t,low,was,now in experience if low and not was and now]
    return max(late),np.median(goals,axis=0)


def program(ref,limits,ready,center,deadline,wait,length,pick,ordinary,role):
    """Run the public clock up to the normal decision. Only read pick at wait."""
    assert 0<wait<=length
    current = ref[:5].copy()
    step,lo,hi = limits[:,:5]
    u = np.zeros((length,6))
    low = False
    for i in range(length+1):
        if i<wait:
            goal = center if role in ('timed','resume') and i>=deadline else ready
        elif i==wait:
            expired = role in ('timed','resume') and i>deadline
            low = not expired and 'pose' in pick
            if low:
                goal = pick['pose'][0]-6*pick['pose'][1]
            elif role=='median' or role=='timed' and expired:
                goal = center
            else:
                goal = ordinary['goal'][:5]
        if i<length:
            u[i,:5] = np.clip((goal-current)/step,-.8,.8)
            current = np.clip(current+step*u[i,:5],lo,hi)
    return u,low
