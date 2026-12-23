"""Compare the motion above a held ball with its apparent descent."""
import cv2
import numpy as np

from .bounce_onset import Pause


def context(image, transform, x, y, radius):
    """Sample a band above the ball in registered coordinates, 12 px/radius."""
    if image is None or transform is None or radius < 8:
        return None
    scale = 12. / radius
    matrix = np.array([[scale, 0., 22.-x*scale], [0., scale, 38.-y*scale], [0., 0., 1.]])
    if transform.shape == (2, 3):
        transform = np.vstack((transform, [0., 0., 1.]))
    mapping = matrix @ transform
    if not np.isfinite(mapping).all() or abs(np.linalg.det(mapping)) < 1.e-8:
        return None
    # No extrapolation across sensor boundaries. The bottom of the band
    # ends 1.4 radii above the mark to exclude the ball itself.
    corners = np.array([[0., 44., 0., 44.], [0., 0., 21., 21.], [1.]*4])
    uv = np.linalg.solve(mapping, corners)
    if np.any(abs(uv[2]) < 1.e-6):
        return None
    xy = uv[:2] / uv[2]
    if np.any(xy < 1) or np.any(xy >= np.array(image.shape[1::-1])[:, None]-1):
        return None
    return cv2.warpPerspective(image, mapping, (45, 22))


def correlate(old, new):
    """Best normalized match allowing two pixels of localization error."""
    return float(cv2.matchTemplate(new, old[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED).max())


def evidence(previous, current, mark):
    """Compare stationary and attached hypotheses on the same exposure."""
    stamp, (x, y, r), old = previous
    t, image, transform = current
    dy = (mark[1]-y) / r
    if old is None or not (.015 <= t-stamp <= .215 and .25 < dy < 3.5):
        return None
    fixed = context(image, transform, x, y, r)
    moving = context(image, transform, mark[0], mark[1], r)
    if fixed is None or moving is None:
        return None
    return dict(stamp=t, source=stamp, down=round(float(dy), 4),
                contrast=round(float(min(old[2:-2, 2:-2].std(), moving.std())), 3),
                fixed=round(correlate(old, fixed), 5), moving=round(correlate(old, moving), 5))


def coupled(row):
    return (row["contrast"] >= 6 and row["moving"] >= .80
            and row["moving"] - row["fixed"] >= .065)


def replay_events(rows):
    """Validate local scalar observations. No image or release flag is replayed."""
    if not isinstance(rows, list):
        raise ValueError("Invalid context history")
    records = {}
    for row in rows:
        if (not isinstance(row, dict)
                or set(row) != {"stamp", "source", "down", "contrast", "fixed", "moving"}
                or any(type(x) not in (int, float) or not np.isfinite(x) for x in row.values())
                or not .015 <= row["stamp"] - row["source"] <= .215
                or not .25 <= row["down"] <= 3.5 or not 0 <= row["contrast"] <= 128
                or not -1 <= row["fixed"] <= 1 or not -1 <= row["moving"] <= 1
                or row["stamp"] in records):
            raise ValueError("Invalid context observation")
        records[row["stamp"]] = row
    return records


class Carry(Pause):
    """Only challenge an existing departure. On coupled motion reacquire the hold."""
    challenge = staticmethod(coupled)

    def __init__(self, blade, *, replay=None):
        super().__init__(blade, firm=True)
        self.frame = self.held = None
        self.events = []
        self.replay = None if replay is None else replay_events(replay)

    def observe(self, t, mark, wrist, blade):
        frame, self.frame = self.frame, None
        if self.released:
            return super().observe(t, mark, wrist, blade)
        value = super().observe(t, mark, wrist, blade)
        if self.rest is None:
            self.held = None
        elif self.released:
            row = None
            if self.replay is not None:
                row = self.replay.get(t)
                if row is not None:
                    when, _, y, radius, *_ = self.rest
                    if (row["source"] != when or
                            abs((mark[1]-y)/radius - row["down"]) > .000051):
                        raise ValueError("Context does not match the held position")
            elif self.held is not None and frame is not None and frame[0] == t:
                row = evidence(self.held, frame, mark)
            if row is not None:
                self.events.append(row)
                if self.challenge(row):
                    super().__init__(self.blade, firm=True)
                    self.held = None
                    return None
        elif self.rest[0] == t:
            self.held = None
            if frame is not None and frame[0] == t:
                _, x, y, r, *_ = self.rest
                self.held = t, (x, y, r), context(frame[1], frame[2], x, y, r)
        return value

    def verify(self):
        if self.replay is not None and self.events != list(self.replay.values()):
            raise ValueError("Unmatched context observations")
