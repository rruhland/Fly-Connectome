"""Bound Ready's idle window and preserve the last untriggered optical lock."""
import json
import time

from .checkpoint import atomic


def renew(trial,sampled):
    n = len(trial.session.log)
    if n<270:
        return False
    if not trial.managed_wait or n>=900:
        return True
    # A steady ball can straddle the old nine-second rollover. Preserve
    # a recent two-frame anchor too, while the longer hold is forming.
    anchor = trial.frames.track.anchor
    return not (trial.frames.locked(sampled) or
                (anchor is not None and sampled-anchor[0]<.25))


def visible_fall(samples,marks):
    """Broad diagnostic for an unlocked wait. Never used to control the arm."""
    previous = None
    for s,(blade,mark,_) in zip(samples,marks):
        if blade is None or mark is None:
            continue
        t = s["stamp"]
        x,y,r = mark
        if previous is not None:
            when,u,v,a = previous
            if (0<t-when<.16 and .55*a<r<1.6*a and abs(x-u)<2.*a
                    and y-v>.75*a and abs(x-blade[0])<5*r and y<blade[1]+r):
                return True
        previous = t,x,y,r
    return False


def save_wait(trial,locks,reason,root):
    """Best effort after idle exit. Never feed a suspected miss to the inverse."""
    if trial.active is not None or any(r["wrote"] for r in trial.session.log):
        return
    if not locks and not visible_fall(trial.samples,trial.marks):
        return
    # Stopping at a fresh green prompt should not replace a previous
    # loss of lock. Keep an interrupted hold if a camera mark disappeared.
    if (reason=="Hold" and len(locks)==1 and trial.marks
            and all(p is not None for p in trial.marks[-1])):
        return
    rows = [dict(stamp=s["stamp"],sampled=s["sampled"],marks=m,wrist=w)
            for s,m,w in zip(trial.samples,trial.marks,trial.frames.wrist_times)]
    data = dict(profile="wait1",reason=reason,blade=trial.frames.track.blade.tolist(),
                locks=locks,rows=rows)
    if getattr(trial.session,"interval_fault",None) is not None:
        data["interval_fault"] = trial.session.interval_fault
    trial.frames.save_context(data)
    try:
        encoded = json.dumps(data,allow_nan=False).encode()
        # One rolling file for sighted motion before lock. It may be a hand.
        name = "latest.json" if locks else "unlocked.json"
        with atomic(root/"waiting"/name) as handle:
            handle.write(encoded)
        if any(not locked for _,locked in locks):
            # Keep separate numeric traces of missed drops across Ready windows.
            with atomic(root/"waiting"/"locks"/f"{time.time_ns()}.json") as handle:
                handle.write(encoded)
    except (OSError,ValueError,TypeError):
        # Missing diagnostics must not interrupt a return or a fresh wait.
        pass
