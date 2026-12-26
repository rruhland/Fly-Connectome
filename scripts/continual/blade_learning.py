"""Learn the residual response of a paddle from a moving side image and encoders."""
import numpy as np
from scipy.optimize import nnls

# Local two-component Ready tangents in mm/degree and CL1038 response basis.
TANGENT = np.array([[3.963492,1.969584,-.030927],[-4.935510,-5.402941,-4.153562]])
GRID = [(w,w*r) for w in (5,7.5,10,15,20,30,45,60) for r in (.1,.25,.5,1.)]


def observations(angles,frames,delay_ms):
    q = np.asarray(angles)
    if q.ndim!=2 or q.shape[1]!=3 or not np.isfinite(q).all():
        raise ValueError('Expected three measured pitch angles per reading')
    if len(frames)<12 or len(q)<12:
        return None
    data = np.asarray(frames)
    if data.ndim!=2 or data.shape[1]!=3 or not np.isfinite(data).all() or not 15<=delay_ms<=85:
        raise ValueError('Expected camera stamps and two coordinates with a known age estimate')
    ticks = np.arange(len(q))/30
    time = data[:,0]-delay_ms*.001
    if (np.diff(time)<=0).any() or data[-1,0]>ticks[-1]+1.e-8:
        raise ValueError('Frames must be in order and available')
    keep = time>=0
    yz = q@TANGENT.T
    if keep.sum()<12 or np.ptp(yz[:,1])<5:
        return None
    time = time[keep]
    age = np.maximum(0.,time[:,None]-ticks[:-1])
    dv = np.diff(np.diff(yz[:,1])*30,prepend=0.)
    modes = np.column_stack([-(np.exp(-d*age)*np.sin(w*age))@dv/w for w,d in GRID])
    rigid = np.column_stack([np.interp(time,ticks,a) for a in yz.T])
    def center(a):
        return a-a.mean(axis=0)
    return center(rigid),center(modes),center(data[keep,1:])


class Blade:
    def __init__(self):
        self.xx = np.zeros((len(GRID),len(GRID)))
        self.xy = np.zeros(len(GRID))
        self.updates = 0

    def update(self,angles,frames,delay_ms):
        sample = observations(angles,frames,delay_ms)
        if sample is None:
            return False
        rigid,mode,image = sample
        # Treat magnification, rotation and static offset as camera properties.
        # Eliminate rigid predictors before estimating any vibration.
        pinv = np.linalg.pinv(rigid)
        x = mode-rigid@(pinv@mode)
        y = image-rigid@(pinv@image)
        direction = (pinv@(image-mode@self.weights()[:,None]@(pinv@image)[1:]))[1]
        if direction@direction<.01:
            return False
        self.xx += x.T@x
        self.xy += x.T@(y@direction)/(direction@direction)
        self.updates += 1
        return True

    def weights(self):
        root = np.linalg.cholesky(self.xx+9*np.eye(len(GRID)))
        gain = nnls(root.T,np.linalg.solve(root,self.xy))[0]
        return gain/max(1.,gain.sum())

    def model(self):
        return [(w,d,float(g)) for (w,d),g in zip(GRID,self.weights(),strict=True) if g>0.]


def setup(warm,frames,age):
    b = Blade()
    b.update([t['encoder'][1:4] for t in warm],frames,age)
    return b


def follow(b,trace,age):
    now = trace[0]['obs']['now']
    frames = [[t-now,*p[:2]] for row in trace for t,p in row['obs']['frames'] if p]
    return b.update([t['encoder'] for t in trace],frames,age)
