"""Screen apparent table departures for moving fingers even in low contrast."""
from math import isfinite

from .bounce_coupling import contours, transport
from .bounce_detach import descent
from .bounce_edge import Edge
from .bounce_smear import fingers, patch


def evidence(before,after,down,contrast):
    attached = fingers(before,after,down)=="attached"
    texture = outline = None
    if not attached:
        texture = transport(before,after,down,contrast=contrast)
        if texture is None or texture<.60*down:
            outline = contours(before,after,down)
    return dict(attached=attached,texture=texture,outline=outline)


def motion(row):
    if row["attached"]:
        return "attached"
    for k,reason in (("texture","texture"),("outline","contour")):
        if row[k] is not None and row[k]>=.60*row["down"]:
            return reason
    return None


def recorded(rows):
    if not isinstance(rows,list):
        raise ValueError("Expected grip observations")
    result = {}
    for row in rows:
        if (not isinstance(row,dict) or
                set(row)!={"stamp","source","down","attached","texture","outline"} or
                any(type(row[k]) not in (int,float) or not isfinite(row[k])
                    for k in ("stamp","source","down")) or
                row["source"]>=row["stamp"] or not .25<row["down"]<3.5 or
                type(row["attached"]) is not bool or
                any(row[k] is not None and (type(row[k]) not in (int,float)
                    or not .25<=row[k]<=1.42*row["down"]) for k in ("texture","outline")) or
                row["stamp"] in result):
            raise ValueError("Invalid grip observation")
        result[row["stamp"]] = row
    return result


class Grip(Edge):
    """Require a fresh pause after the area around a held ball moves with it."""
    def __init__(self,blade,*,timing,contrast=1.75,review=False,observations=None,**options):
        super().__init__(blade,timing=timing,**options)
        self.contrast = contrast
        self.grip = self.inspect = None
        self.review = review
        self.vetoes = []
        self.observations = []
        if (observations is None)!=(self.saved is None):
            raise ValueError("Grip replay requires the complete edge history")
        self.measurements = None if observations is None else recorded(observations)

    def verify(self):
        super().verify()
        if self.measurements is not None and self.observations!=list(self.measurements.values()):
            raise ValueError("Unused grip observations")

    def compare(self,t,source,down,before,after):
        if not .25<down<3.5:
            return None
        if self.measurements is not None:
            row = self.measurements.get(t)
            if row is not None and (row["source"]!=source or abs(row["down"]-down)>1.e-6):
                raise ValueError("Grip evidence does not match the held ball")
        elif before is not None and after is not None:
            row = dict(stamp=t,source=source,down=float(down),
                       **evidence(before,after,down,self.contrast))
        else:
            row = None
        if row is not None:
            self.observations.append(row)
        return row

    def observe(self,t,mark,wrist,blade):
        if self.released:
            return super().observe(t,mark,wrist,blade)
        frame,rest = self.frame,self.rest
        if self.inspect is not None:
            return self.next_frame(t,mark,wrist,blade)
        value = super().observe(t,mark,wrist,blade)
        if frame is not None and frame[0]!=t:
            frame = None
        if not self.released:
            if self.rest is None:
                self.grip = None
            elif self.rest[0]==t:
                self.grip = patch(frame,*self.rest[1:4])
            return value
        if rest is None or self.cue not in ("table","paired") or mark is None:
            return value
        _,x,y,r,*_ = rest
        down = (mark[1]-y)/r
        current = patch(frame,x,y,r)
        row = self.compare(t,rest[0],down,self.grip,current)
        reason = motion(row) if row is not None else None
        if reason is None:
            return value
        self.vetoes.append((t,reason,float(down)))
        self.released = False
        self.cue = None
        if self.review:
            self.inspect = ((t,tuple(mark)),self.wrist_stamp(),current)
            return None
        return self.reject(t)

    def wrist_stamp(self):
        return self.timing[-1][0] if self.timing and self.timing[-1] is not None else None

    def next_frame(self,t,mark,wrist,blade):
        previous,last,grip = self.inspect
        frame = self.frame
        self.inspect = self.frame = self.color = None
        wt = self.wrist_stamp()
        if (wt is None or last is None or wt<=last or abs(wt-t)>.05
                or (frame is not None and frame[0]!=t)
                or not descent(t,mark,wrist,blade,self.blade,self.rest,previous)):
            return self.reject(t)
        _,x,y,r,*_ = self.rest
        step = (mark[1]-previous[1][1])/r
        current = patch(frame,x,y,r)
        row = self.compare(t,previous[0],step,grip,current)
        if row is None or .020*step/(t-previous[0])<.75 or motion(row) is not None:
            return self.reject(t)
        self.released,self.cue = True,"continued"
        self.previous = (t,*mark[:2])
        return float((self.blade[1]-mark[1])*.020/self.radius-.026)

    def reject(self,t):
        self.rejected = t
        self.rest = self.held = self.grip = self.radius = self.anchor = None
        self.previous = self.last_wrist = self.initial = self.pending = self.cue = None
        self.history.clear()
        self.samples.clear()
        return None
