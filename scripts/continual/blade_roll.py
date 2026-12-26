"""CL1147. Estimate roll before release and learn remaining bias from visible falls."""
from dataclasses import dataclass
from math import atan2,degrees
from . import fall_vertical


def clip(v):
    return min(15.,max(-15.,v))


def observe(image):
    from .desk_marks import black_face
    center,shape = black_face(image)
    if center is None:
        return None
    angle = .5*degrees(atan2(2*shape[0,1],shape[0,0]-shape[1,1]))
    return dict(angle=angle,center=center.tolist(),shape=shape.tolist())


@dataclass
class Memory:
    mode: str
    n: int = 0
    bias: float = 0.

    def start(self,reading,encoder,mount):
        if reading is None:
            return dict(pred=None,angle=0.)
        pred = float(reading['angle'])
        if self.mode!='blade':
            pred -= mount+sum(encoder[1:4])
        return dict(pred=pred,angle=clip(pred+self.bias))

    def learn(self,decision,history):
        cue = fall_vertical.slope(history)
        if cue and decision['pred'] is not None and self.mode=='adapt':
            offset = decision['angle']+cue['angle']-decision['pred']
            self.n += 1
            self.bias += (offset-self.bias)/self.n
        return cue
