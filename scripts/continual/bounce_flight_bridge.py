"""Bound vertical readout near impact and bridge one lost desk exchange."""
import math

from .bounce_relay import Relay


class FlightBridge(Relay):
    """Keep the measurement clock separate from short-lived predictions.

    Desk heights use the original, stationary drop plane. That plane is an
    uncertainty boundary for extrapolation, not evidence of contact. A new
    measurement can be below it. A rebound is never integrated from impact.
    """

    def __init__(self):
        super().__init__()
        self.plane = None
        self.bridged = []
        self._extra = None

    def observe(self,track,center,t,point,blade,mark,stamp):
        if track.released:
            self.plane = float(center[2])
        super().observe(track,center,t,point,blade,mark,stamp)

    def capture(self,t,point):
        # Start a new fit after a missed exposure or a measured reversal.
        # The parent already detects large slope changes. Even a slow rise
        # must discard incoming velocity when it follows a descent.
        if self.plane is not None and self.samples and point is not None:
            stamp,last = self.samples[-1]
            if t-stamp>.090 or (len(self.samples)>=2 and
                    last[2]<self.samples[-2][1][2]-.006 and point[2]>last[2]+.006):
                self.samples.clear()
        super().capture(t,point)

    def read(self,t,project):
        estimate = super().read(t,project)
        if not project or self.plane is None or not self.samples:
            return estimate
        stamp,last = self.samples[-1]
        lag = t-stamp
        floor = min(self.plane,last[2])
        if estimate is not None:
            if estimate[2]<floor and not (self.used and self.used[-1][0]==t):
                self.bridged.append((t,stamp,"plane"))
                estimate[2] = floor
            return estimate
        # The base clock expires at 90 ms. Extend once only, and never by
        # chaining estimates. Fresh wrist fallback takes precedence above.
        if len(self.samples)<2 or not .09<lag<=.125 or (
                self._extra is not None and self._extra[0]==stamp and self._extra[1]!=t):
            return None
        prev,first = self.samples[-2]
        dt = stamp-prev
        dz = last[2]-first[2]
        height = last[2]-self.plane
        if not (.015<=dt<=.09 and .012<height<.42 and abs(dz)>.005):
            return None
        speed = dz/dt-4.905*dt
        if abs(speed)>3.5:
            return None
        # A brief plane crossing can terminate the falling arc. Do not
        # continue a guessed trajectory across an unseen bounce.
        arrival = (math.sqrt(speed*speed+19.62*height)+speed)/9.81
        if lag>arrival+.040:
            return None
        point = last.copy()
        point[2] = max(self.plane,last[2]+lag*(speed-4.905*lag))
        if self._extra!=(stamp,t):
            self._extra = stamp,t
            self.bridged.append((t,stamp,"arrival" if lag>=arrival else "coast"))
        return point
