"""CL1804. New early-flight renderer. No geometry is passed to the reader."""
from dataclasses import asdict,dataclass
from pathlib import Path

import numpy as np

from . import desk_cameras as lens

ROOT = Path('artifacts/cl1804_new_desk')
RADIUS = .020
SHIFT = .040
G = 9.81
KINDS = ('empty','still','near','far','genuine')
WIDTH,HEIGHT = 640,480


@dataclass(frozen=True)
class Setup:
    eye: tuple
    aim: tuple
    roll: float
    focal: float
    power: float
    age: float
    shutter: float
    quality: int
    noise: float
    gains: tuple
    light: tuple
    ambient: float
    phase: float
    post: int
    seed: int

    def camera(self):
        c = lens.lens(self.eye,np.subtract(self.aim,self.eye),lens.UP,self.focal,False)
        a,b = np.cos(self.roll),np.sin(self.roll)
        c.axes[:2] = np.array([[a,b],[-b,a]])@c.axes[:2]
        return c


def install(seq,group):
    j = 2*seq+group%2
    seed = 1804100+j
    rand = np.random.default_rng(seed)
    u = rand.uniform
    a = u(-.36,.36)
    depth = u(.425,.625)
    eye = (depth*np.cos(a),depth*np.sin(a),u(.096,.235))
    aim = (0.,u(-.044,.044),u(.107,.147))
    lamp = lens.unit(np.array([u(-1.,.7),u(-1.2,-.2),u(.45,1.)]))
    long = ((seq+group%2)%3!=0)
    shutter = u(.026,.033) if long else u(.012,.020)
    gain = np.array([u(.9,1.11),u(.91,1.08),u(.9,1.08)])*u(.86,1.02)
    power = (1.17,1.63,2.08,2.37)[(seq+2*group)%4]+u(-.06,.06)
    # Vary the obstruction independently of whether this is a switch.
    return Setup(eye,aim,u(-.075,.075),u(492.,615.),power,u(.023,.061),
                 shutter,int(rand.integers(69,93)),u(1.6,4.2),tuple(gain),tuple(lamp),u(.35,.62),
                 u(-np.pi,np.pi),int((seq+group)%2),seed)


@dataclass(frozen=True)
class Fall:
    seed: int
    pos: tuple
    drift: tuple
    hue: tuple
    phase: float
    poll: float
    held: bool

    def contact(self):
        return np.sqrt(2.*(self.pos[2]-.026)/G)

    def point(self,t):
        elapsed = 0. if self.held else max(0.,float(t))
        return np.array(self.pos)+np.r_[self.drift,0.]*elapsed-[0.,0.,.5*G*elapsed**2]


def release(seq,group,k):
    seed = 1804200+seq*15+group*5+k
    rng = np.random.default_rng(seed)
    u = rng.uniform
    return Fall(seed,(u(-.022,.022),u(-.023,.023),u(.219,.268)),tuple(u(-.052,.052,2)),
                (u(9.,25.),u(101.,137.),u(219.,251.)),u(0.,1./30),u(0.,1./30),k==4)


def background(setup):
    import cv2
    rng = np.random.default_rng(setup.seed+9000)
    mat = cv2.resize(rng.normal(0.,11.,(10,14,3)).astype(np.float32),(WIDTH,HEIGHT))
    mat += rng.uniform(114.,173.,3)
    mat += np.linspace(-17.,21.,HEIGHT,dtype=np.float32)[:,None,None]
    for _ in range(24):
        x = int(rng.integers(WIDTH))
        y = int(rng.integers(HEIGHT))
        cv2.rectangle(mat,(x,y),(x+int(rng.integers(12,96)),y+int(rng.integers(2,13))),
                      rng.uniform(73.,172.,3).tolist(),-1)
    c = setup.camera()
    rim = np.column_stack([lens.CIRCLE*.076,np.zeros(64)])
    top = c.project(rim+[0.,0.,.006])
    bottom = c.project(rim-[0.,0.,.006])
    cv2.line(mat,*np.int32(c.project(np.array([[0.,-.05,0.],[0.,-.19,0.]]))),(65.,86.,121.),14)
    outline = cv2.convexHull(np.int32(np.vstack((top,bottom))))
    cv2.fillConvexPoly(mat,outline,(26.,31.,182.))
    if setup.eye[2]>.006:
        cv2.fillConvexPoly(mat,np.int32(top),(32.,33.,35.))
    return np.clip(mat,0.,255.)


class Render:
    def __init__(self,setup,fall):
        import cv2
        self.config = setup
        self.cam = setup.camera()
        self.fall = fall
        self.background = background(setup)
        self.base = np.power(self.background/255.,setup.power)
        self.color = np.power(np.array(fall.hue,dtype=np.float32)/255.,setup.power)
        self.obstacle = np.zeros((HEIGHT,WIDTH),np.uint8)
        if setup.post:
            # A slanted strip between the lens and the work surface.
            start = self.cam.project(np.array([0.,0.,.074]))
            offset = np.random.default_rng(setup.seed+320).uniform(-17.,17.)
            a,b = np.int32(start+[0.,offset])
            cv2.line(self.obstacle,(a-92,b-12),(a+92,b+12),255,13,cv2.LINE_AA)

    def stamps(self):
        f,s = self.fall,self.config
        stamps = np.arange(-8,15)/30.+f.phase
        valid = stamps[stamps-s.age+s.shutter*.5<f.contact()]
        assert 12<=len(valid)<=20
        return valid.tolist()

    def timing(self,stamp):
        f,s = self.fall,self.config
        mid = stamp-s.age
        grid = mid+np.linspace(-8.,8.,17)*s.shutter/17.
        host = f.poll+np.ceil((stamp+.009-f.poll)*30.)/30.
        return grid,host

    def centers(self,times,kind):
        if kind not in KINDS:
            raise ValueError(kind)
        mid = np.mean(times)
        shift = dict(near=-SHIFT,far=SHIFT).get(kind,0.)
        return np.stack([self.fall.point(mid if kind=='still' else t)+shift*self.cam.axes[2] for t in times])

    def image(self,j,stamp,kind,noise):
        import cv2
        s,c = self.config,self.cam
        times,host = self.timing(stamp)
        xyz = self.centers(times,kind)
        uv = c.project(xyz)
        radii = c.focal*RADIUS/((xyz-c.eye)@c.axes[2])
        center = uv.mean(0)
        r = float(radii.mean())
        mean = self.base.copy()
        hidden = 0.
        if kind!='empty':
            for (x,y),size in zip(uv,radii,strict=True):
                low = np.maximum(0,np.floor([x-size-1,y-size-1])).astype(int)
                high = np.minimum([WIDTH,HEIGHT],np.ceil([x+size+1,y+size+1])).astype(int)
                a,b = low
                d,e = high
                if d<=a or e<=b:
                    continue
                box = np.s_[b:e,a:d]
                yy,xx = np.ogrid[b:e,a:d]
                u,v = (xx-x)/size,(yy-y)/size
                square = u*u+v*v
                alpha = np.clip((1.-np.sqrt(square))*size+.5,0.,1.)
                light = (s.light[0]*u+s.light[1]*v+s.light[2]*np.sqrt(np.maximum(0.,1.-square)))
                level = s.ambient+(1-s.ambient)*np.maximum(0.,light)
                hidden += float((alpha*self.obstacle[box]).sum()/max(1.,255.*alpha.sum()))/len(times)
                mean[box] += alpha[...,None]*(level[...,None]*self.color-self.base[box])/len(times)
        # The physical occluder is stationary over each exposure.
        if s.post:
            blocked = self.obstacle[:,:,None].astype(np.float32)/255.
            mean += blocked*(np.array([.08,.095,.105],np.float32)-mean)
        # Exposure control with small low-frequency drift and changing white balance.
        a = np.sin(5.1*stamp+s.phase)
        gains = np.array(s.gains,np.float32)*(1.+a*np.array([.061,.052,.045],np.float32))
        raw = 255.*gains*np.power(np.clip(mean,0.,1.),1./s.power)
        raw = cv2.GaussianBlur(np.clip(raw+noise,0.,255.).astype(np.uint8),(5,5),1.03)
        ok,encoded = cv2.imencode('.jpg',raw,[cv2.IMWRITE_JPEG_QUALITY,s.quality])
        assert ok
        return cv2.imdecode(encoded,cv2.IMREAD_COLOR),dict(center=center.tolist(),r=r,hidden=hidden,
             read=float(host),t=stamp,until=float(self.fall.contact()-host))

    def noise(self,j):
        rng = np.random.default_rng([self.fall.seed,j])
        return rng.normal(0.,self.config.noise,(HEIGHT,WIDTH,3)).astype(np.float32)
