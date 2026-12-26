"""CL1484. Distinguish absent camera evidence from a rejected visible ball.

Offline diagnostics only. No release, continuation or stopping permissions.
"""
from dataclasses import dataclass
from math import isfinite

LEVELS = ("fixed", "adaptive")


@dataclass
class Gap:
    """Local side-view gap in held radii. No arm or simulation state."""

    stamp: float | None = None
    previous: float | None = None
    descent: float | None = None
    low: float | None = None

    def observe(self, stamp, now, gap):
        """Flag only the current image. Timestamp and consuming read in ms."""
        if not isfinite(now) or not isfinite(stamp) or stamp > now + 1e-7:
            raise ValueError("Noncausal image")
        if self.stamp is not None and self.stamp >= stamp:
            raise ValueError("Duplicate or reordered frame")
        if gap is not None and not isfinite(gap):
            raise ValueError("Invalid gap")
        dt = stamp - self.stamp if self.stamp is not None else None
        old = self.previous
        self.stamp, self.previous = stamp, gap
        if old is None or gap is None or dt > 85:
            self.descent = None
            return ()
        speed = (gap - old) * 20 / dt
        if self.low is None:
            if speed < -.28:
                self.descent = gap if self.descent is None else min(self.descent, gap)
            elif self.descent is not None:
                if speed > .28:
                    self.low = self.descent
                else:
                    self.descent = min(self.descent, gap)
        if now - stamp >= 70 or speed >= 0:
            return ()
        alerts = []
        if gap < 0:
            alerts.append("fixed")
        if self.low is not None and gap < self.low - 1.3:
            alerts.append("adaptive")
        return tuple(alerts)


def inspect(reads):
    """One row per active read with an ordered list of newly delivered frames.

    Frames have stamp, reconstructed point flag, ball presence, face presence,
    moving gap and wrist presence. The last frame in a batch controls that read.
    """
    state = Gap()
    latest = None
    rows = []
    for now, batch in reads:
        if not isfinite(now) or rows and now <= rows[-1]["now"]:
            raise ValueError("Invalid read clock")
        for frame in batch:
            flags = state.observe(frame["stamp"], now, frame["gap"])
            latest = frame
        stale = latest is None or now - latest["stamp"] >= 70
        rows.append(dict(now=now, ok=not stale and latest["point"],
                         raw=not stale and latest["ball"], stale=stale,
                         flags=flags if batch and not stale else (),
                         gap=latest["gap"] if latest else None,
                         wrist=bool(latest and latest["wrist"]), low=state.low))
    return rows


def describe(rows):
    """Detected interruptions in zero-based active read ordinals."""
    def first(test):
        return next((i for i, r in enumerate(rows) if test(r)), len(rows))

    cut = first(lambda r: not r["ok"])
    loss = rows[cut] if cut < len(rows) else None
    return dict(n=len(rows), cut=cut, raw=first(lambda r: not r["raw"]),
                stamp_ms=loss["now"] if loss else None,
                flags=loss["flags"] if loss else (), low=rows[-1]["low"] if rows else None,
                gap=loss["gap"] if loss else None, wrist=loss["wrist"] if loss else None,
                restored=sum(r["ok"] for r in rows[cut:]),
                first={k: first(lambda r: k in r["flags"]) for k in LEVELS})


def cuts(native, desk):
    """Apply a Desk stress in simulation only. Respect every actual read cap."""
    limit = min(native["cut"], desk["n"])
    raw = min(limit, desk["raw"])
    timed = min(limit, desk["cut"])
    return dict(timed=timed, raw=raw, **{
        k: min(raw, native["first"][k]) if k in desk["flags"] else timed
        for k in LEVELS
    })
