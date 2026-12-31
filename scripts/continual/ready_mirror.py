"""CL2008. Offline comparison for joint motion on one sequential Ready recording session."""
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import fmean

from . import body_mirror as arm, field_receipts as reader

COUNTS=4096./math.tau
TITLE="SO-101 motion mirror"
NOTICE="Offline joint displacement only. This tool cannot establish contact, safety or readiness to move."


@dataclass(frozen=True)
class Tape:
    samples: tuple
    allow: bool
    status: str
    synthetic: bool=False


def extract(attempt,synthetic=False):
    """Align *acknowledged* reference changes with following joint measurements."""
    if attempt.partial:
        raise ValueError("Incomplete evidence format")
    def diff(x,start):
        return tuple(COUNTS*(x[j]-start[j]) for j in range(1,4))
    samples=[]
    for o,receipt,b in attempt.transitions():
        if not samples:
            q0,u0,t0=o.q,o.ref,o.time
        samples.append((o.time-t0,receipt.ack-t0,diff(receipt.issued,u0),b.time-t0,diff(b.q,q0)))
    return Tape(tuple(samples),attempt.eligible,
                "complete" if attempt.eligible else ", ".join(attempt.reasons),synthetic)


def local(paths):
    """Strict copies in explicit chronological order. Nothing here opens a port."""
    previous=None
    synthetic=None
    for i,path in enumerate(paths,1):
        try:
            raw=reader.load(Path(path))
            attempt=reader.parse(raw)
            start=raw["exchanges"][0]["start"]
            if previous is not None and start<=previous:
                raise ValueError("Overlapping inputs")
            previous=max(raw["exchanges"][-1]["ack"],
                         (raw.get("terminal_feedback") or {}).get("sampled",start))
            flag=raw.get("synthetic",False)
            if type(flag) is not bool or (synthetic is not None and synthetic!=flag):
                raise ValueError("Do not mix synthetic and real records")
            synthetic=flag
            yield extract(attempt,flag)
        except (KeyError,ValueError,TypeError,IndexError,ArithmeticError,RecursionError):
            raise ValueError(f"Record {i} failed validation. Use chronological copies from a single Ready v3 session.") from None


def average(rows):
    def errors(row,key):
        return [abs(x-y) for x,y in zip(row["measured"],row[key],strict=True)]
    out=dict(n=len(rows))
    if not rows:
        return out
    for k in ("fixed","delay","learned"):
        losses=[errors(row,k) for row in rows]
        out[k]=dict(mae=fmean(fmean(d) for d in losses),
                    peak=max(max(d) for d in losses),axis=list(map(fmean,zip(*losses,strict=True))))
    return out


class Mirror:
    def __init__(self,weights):
        self.fixed=arm.Curve(weights)
        self.live=deepcopy(self.fixed)
        self.lag=arm.Delay()
        self.learned=0

    def review(self,tape):
        """Make all comparisons before applying eligibility to next-drop learning."""
        working=deepcopy(self.live)
        delayed=deepcopy(self.lag)
        memory_before=self.learned
        rows=[]
        late=0
        run=None
        for read,ack,u,observed,q in tape.samples:
            if run is None:
                run=arm.Response(working,arm.ZERO,read)
            if abs(read-run.time)>1.e-8:
                raise ValueError("Missing transition")
            deadline=read+1./30.
            run.acknowledge(u,ack)
            guess=None
            if deadline>=ack:
                guess=dict(fixed=self.fixed.predict(run.issues,deadline),
                           delay=self.lag.predict(run.levels),
                           learned=self.live.predict(run.issues,deadline))
            else:
                late+=1
            # The open prediction never receives this measurement. Only the
            # candidate memory for the next drop gets access to this update.
            q=arm.values(q)
            run.feedback(q,observed)
            delayed.observe(run.levels,q)
            if guess is not None:
                rows.append(dict(ms=observed*1000.,measured=q,**guess))
        keep=bool(tape.allow and rows and not late)
        if keep:
            self.live,self.lag=working,delayed
            self.learned+=1
        status="late for nominal forecast" if late else tape.status
        return dict(prior_attempts=memory_before,learned_for_next=keep,late=late,
                    status=status,summary=average(rows),rows=rows)


def compare(weights,tapes,source):
    host=Mirror(weights)
    trials=[]
    for tape in tapes:
        if tape.synthetic:
            source="Synthetic Ready examples"
        trials.append(host.review(tape))
    if not trials:
        raise ValueError("No recordings")
    return dict(title=TITLE,source=source,notice=NOTICE,trials=trials,updates=host.learned,
                summary=average([x for tr in trials for x in tr["rows"]]))
