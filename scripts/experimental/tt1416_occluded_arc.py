"""Keep an approach's fitted bounce and its supporting rays on the same clock."""
from . import tt1371_wrist_planes as planes

HOLD = .24


class Readout(planes.Readout):
    """Use the existing crossing validity window to bridge short gaps in RGB."""
    def step(self, tick, camera, sight, stock):
        now = tick/60
        active = (self.turn is not None and now-self.turn[2] <= HOLD and
                  -.16 <= now-self.turn[0] <= .24)
        if sight is not None and sight.area >= 2:
            if self.rays and now-self.rays[-1][0] > .12 and not active:
                self.rays.clear()
            self.rays.append((now, *planes.planes(camera, sight)))
            if len(self.rays) >= 4 and sight.area >= 5:
                result = planes.estimate(self.rays)
                if result is not None:
                    self.turn = (*result, now)
        if self.turn is not None:
            when, x, seen = self.turn
            age = now-when
            if now-seen <= HOLD and -.16 <= age <= .24:
                v = x[3:6] if age < 0. else x[6:9]
                optical = planes.prior.advance(x[:3], v, age)
                if -1.58 < optical[1] < -.20 and (stock is None or stock[4] < 0.):
                    return optical
        return stock


class OccludedArc(planes.WristPlanes):
    def __init__(self, nominal, memory):
        super().__init__(nominal, memory)
        self.readout = Readout()
