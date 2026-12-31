"""CL1982. Causal two-view optical evidence only, no operation or release authority."""
from dataclasses import dataclass

import numpy as np

from . import release_optics as baseline


@dataclass(frozen=True, slots=True)
class Arc:
    # Pixels in units of squared apparent held radius. Area after removing a
    # fitted contribution of the held ball color, plus ball streak variance.
    above: float
    below: float
    near: float
    span: float


def sample_color(image, circle):
    x, y, r = circle
    l, t, right, b = map(round, (x-.35*r, y-.35*r, x+.35*r, y+.35*r))
    if l < 0 or t < 0 or right > image.shape[1] or b > image.shape[0] or min(right-l, b-t)<3:
        return
    return np.median(image[t:b, l:right].reshape(-1, 3), axis=0).astype(np.float32)


def measure(empty, image, circle, scale, color, relative=False):
    """Assess the lower silhouette even if the opening fingers overlap the top.

    A blurred ball mixes its color with each background pixel. Remove the
    nearest such mixture. Look for residual foreground extending into the
    space immediately beside or underneath the falling target.
    """
    import cv2
    x, y, _ = circle
    l, t, right, b = map(round, (x-2.2*scale, y-2.2*scale, x+2.2*scale, y+2.2*scale))
    if (color is None or not np.isfinite(scale) or scale<5 or l<0 or t<0 or
            right>image.shape[1] or b>image.shape[0]):
        return
    region = np.s_[t:b, l:right]
    wall = empty[region].astype(np.float32)
    d = image[region].astype(np.float32)-wall
    a = color-wall
    inner = lambda u, v: np.einsum("ijk,ijk->ij", u, v)
    alpha = np.clip(inner(d, a)/np.maximum(30.**2, inner(a, a)), 0., 1.)
    other = d-a*alpha[:, :, None]
    residual = (inner(other, other) > 29.**2) & (inner(d, d)>35.**2)
    if relative:
        # A support can have weak contrast and still be inconsistent with
        # the mixture along the ball-color ray. Keep a sensor noise floor.
        magnitude = inner(d, d)
        residual = ((magnitude>24.**2) & (inner(other, other)>16.**2)
                    & (inner(other, other)>.12*magnitude))
    mask = cv2.morphologyEx(residual.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    v, u = np.ogrid[t:b, l:right]
    up = (y-v)/scale
    side = (u-x)/scale
    rho = side**2+up**2
    near = rho < 1.67**2
    band = (rho > 1.03**2) & (rho < 2.03**2)
    def area(keep):
        return float((keep & (mask > 0)).sum()/scale**2)
    # A vertical streak is broader than a circular image. Use color mixture
    # fraction as weight rather than the size of a thresholded bounding box.
    fg = np.maximum(alpha-.10, 0.)*(abs(side)<1.14)*(inner(other, other)<25.**2)
    mass = fg.sum()
    if mass < .45*scale**2:
        return
    fg /= mass
    def variance(p):
        return np.sum(fg*p*p)-np.sum(fg*p)**2
    return Arc(area(band & (up>0.)), area(band & (up<=.25)), area(near),
               float(variance(up)-variance(side)))


class Observer:
    """Track an initial grasp in either view, then test both available views."""
    def __init__(self, relative=False):
        self.relative = relative
        self.parent = baseline.Observer()
        self.memory = None

    def read(self, now, blade, frames, images):
        evidence = self.parent.read(now, blade, frames, images)
        rest = self.parent.tracker._rest
        if images is None or rest is None:
            self.memory = None
            return evidence, None
        # The baseline validates image dimensions, stamps and availability.
        side = {im.stamp: im.bgr for im in images.side}
        wrist = {im.stamp: im.bgr for im in images.wrist}
        empty = images.empty_side.bgr, images.empty_wrist.bgr
        if rest.t in side and rest.wrist_stamp in wrist:
            reference = (rest.x, rest.y, rest.radius), rest.wrist
            color, history = [], []
            for e, image, circle in zip(empty, (side[rest.t], wrist[rest.wrist_stamp]), reference):
                color.append(sample_color(image, circle))
                history.append(measure(e, image, circle, circle[2], color[-1], self.relative))
            if all(history):
                self.memory = rest.t, color, history
        if not evidence.paired or self.memory is None:
            return evidence, None
        latest = frames[-1]
        lock, color, old = self.memory
        if (latest.stamp-lock>.24 or latest.stamp not in side or latest.wrist_stamp not in wrist):
            return evidence, None
        mark = latest.ball
        hand = latest.wrist
        a = measure(empty[0], side[latest.stamp], mark, rest.radius, color[0], self.relative)
        wr = float(np.clip(hand[2], .9*rest.wrist[2], 1.25*rest.wrist[2]))
        b = measure(empty[1], wrist[latest.wrist_stamp], hand, wr, color[1], self.relative)
        if a is None or b is None:
            return evidence, None
        down = (mark[1]-rest.y)*.020/rest.radius
        points = self.parent.tracker._track.points
        dt = points[-1].t-points[-2].t
        speed = (points[-2].up-points[-1].up)/dt+.5*9.81*dt
        values = dict(side=a, wrist=b, initial_side=old[0], initial_wrist=old[1],
                      drop=down, speed=speed, expected=float(np.sqrt(2.*9.81*down)),
                      size=mark[2]/rest.radius)
        return evidence, values


class Gate:
    """Independent contrasts, all on the same completed exposures."""
    def __init__(self):
        self.watch = Observer(relative=True)
        self.prior = None

    def read(self, now, blade, frames, images=None):
        evidence, info = self.watch.read(now, blade, frames, images)
        strict = evidence.strict
        modes = dict(strict=strict.engage, paired=evidence.paired, cross=evidence.cross,
                     side=False, arc=False, late=False, checked=False)
        if info is None:
            return strict, modes, info
        a, b = info["side"], info["wrist"]
        old, other = info["initial_side"], info["initial_wrist"]
        lock = max(old.above, other.above) > .35
        modes["side"] = lock and a.below < .08
        modes["arc"] = modes["side"] and b.below < .08
        modes["late"] = modes["arc"] and info["drop"] >= .08
        slope = a.span*.020/info["drop"]
        info["smear"] = slope
        info["ratio"] = None
        earlier = self.prior
        if modes["arc"] and earlier is not None and .01 < now-earlier[0] < .09:
            if earlier[1] > .01:
                info["ratio"] = slope/earlier[1]
                modes["checked"] = (modes["late"] and info["ratio"] > .78
                                    and abs(info["speed"]-info["expected"]) < .10)
        if modes["arc"]:
            self.prior = now, slope
        return strict, modes, info


class Follow(Gate):
    """Use the recent clear observation to check a later tracked streak."""
    def __init__(self):
        super().__init__()
        self.anchor = None

    def read(self, now, blade, frames, images=None):
        strict, modes, info = super().read(now, blade, frames, images)
        modes["follow"] = modes["checked"]
        parent = self.watch.parent.tracker
        rest = parent._rest
        f = frames[-1] if frames else None
        if (self.anchor is not None and images and f and rest and self.watch.memory and
                strict.stamp == f.stamp and f.ball and f.face and f.wrist
                and not f.wrist_repeated and strict.reason in ("measured", "enlarged")
                and 0. < now-f.stamp < .060 and abs(f.wrist_stamp-f.stamp) < .045):
            stamp, wstamp, previous, slope = self.anchor
            elapsed = f.stamp-stamp
            down = (f.ball[1]-rest.y)*.020/rest.radius
            if (.012 < elapsed < .098 and f.wrist_stamp>wstamp and slope>.01
                    and .08 <= down <= .19 and down>previous and stamp>rest.t
                    and strict.offset[1] > .05 and abs(strict.offset[0])<.075):
                speed = (down-previous)/elapsed+.5*9.81*elapsed
                side = next((i.bgr for i in images.side if i.stamp==f.stamp), None)
                wrist = next((i.bgr for i in images.wrist if i.stamp==f.wrist_stamp), None)
                if side is not None and wrist is not None:
                    color = self.watch.memory[1]
                    wr = float(np.clip(f.wrist[2], .9*rest.wrist[2], 1.25*rest.wrist[2]))
                    a = measure(images.empty_side.bgr, side, f.ball, rest.radius, color[0], True)
                    b = measure(images.empty_wrist.bgr, wrist, f.wrist, wr, color[1], True)
                    if a and b and max(a.below, b.below)<.08:
                        modes["follow"] |= bool(abs(speed-np.sqrt(2.*9.81*down)) < .10
                                                and a.span*.020/down > .78*slope)
        if modes["arc"]:
            self.anchor = f.stamp, f.wrist_stamp, info["drop"], info["smear"]
        return strict, modes, info
