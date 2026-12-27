"""CL1797. Estimate color response from blurred incoming pixels."""
from pathlib import Path

import numpy as np

from . import side_mass as memory, side_mix as model

ROOT = Path('artifacts/cl1797_side_response')
POWERS = np.asarray([1.,1.4,1.8,2.2,2.6])
ROLES = ('online','linear','display')


def chord(im,bg,color,p):
    """In decoded light, approximate a mixed color by a disk and its background."""
    x,d,c = [np.power(k/255.,p) for k in (im,bg,color)]
    diff = c-d
    weight = np.clip(((x-d)*diff).sum(-1)/np.maximum(1.e-6,(diff*diff).sum(-1)),0.,1.)
    fit = np.power(np.maximum(d+weight[...,None]*diff,0.),1./p)*255.
    return np.linalg.norm(im-fit,axis=-1)


def patch(image,setup,center):
    c,r,base = setup
    x,y = center
    a,b = max(0,round(x-3*r)),min(image.shape[1],round(x+3*r))
    j,k = max(0,round(y-5*r)),min(image.shape[0],round(y+5*r))
    if b-a>=r and k-j>=r:
        return image[j:k,a:b].astype(np.float32),base[j:k,a:b],a,j


def lesson(image,setup,ball):
    c,r,_ = setup
    box = patch(image,setup,ball[:2])
    if box is None:
        return
    im,bg,a,j = box
    y,x = np.ogrid[:len(im),:im.shape[1]]
    zone = (abs(x+a-ball[0])<=r) & (abs(y+j-ball[1])<2*r)
    line = c-bg
    norm = (line*line).sum(2)
    mix = (line*(im-bg)).sum(2)/np.maximum(1.,norm)
    visible = zone & (norm>3600.) & (mix>.15) & (mix<.85)
    if visible.sum()>=r*r*.25:
        x,d = im[visible],bg[visible]
        return np.array([np.minimum(40.,chord(x,d,c,p)).mean() for p in POWERS])


def mass(im,bg,c,p):
    # Eliminate the unknown brightness of the ball by projecting out its color.
    x,d,b = [np.power(k/255.,p) for k in (im,bg,c)]
    norm = max(1.e-8,float(b@b))
    independent = d-((d*b).sum(2)/norm)[:,:,None]*b
    den = (independent*independent).sum(2)
    weight = np.clip((x*independent).sum(2)/np.maximum(den,1.e-8),0.,1.)
    fill = 1.-weight
    rest = x-weight[:,:,None]*d
    gain = np.clip((rest*b).sum(2)/norm,0.,1.5)
    mix = weight[:,:,None]*d+gain[:,:,None]*b
    error = np.linalg.norm(255.*np.power(mix,1./p)-im,axis=2)
    mask = (den>.005) & (error<32.) & (fill>.14) & (gain>.25*fill) & (gain<1.75*fill)
    return fill,mask


def locate(image,setup,forecast,p):
    import cv2
    c,r,_ = setup
    box = patch(image,setup,forecast)
    if box is None:
        return
    im,bg,x0,y0 = box
    fill,mask = mass(im,bg,c,p)
    count,label,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = []
    for i in range(1,count):
        if stats[i,4]<r*r:
            continue
        ys,xs = np.where(label==i)
        w = fill[ys,xs].astype(float)
        area = w.sum()/(np.pi*r*r)
        if not .5<area<1.5:
            continue
        w /= w.sum()
        u,v = w@xs,w@ys
        spread = float(np.sqrt(max(0.,12*w@((ys-v)**2-(xs-u)**2)))/r)
        center = [float(u+x0),float(v+y0)]
        delta = float(np.linalg.norm(np.subtract(forecast,center))/r)
        if spread>=1.1 and delta<=1.:
            candidates.append(dict(delta=delta,center=center,area=float(area),spread=spread))
    if len(candidates)==1:
        return candidates[0]


class Learner:
    def __init__(self):
        self.anchor = memory.Reader()
        self.weight = np.zeros(len(POWERS))
        self.history = {p:[] for p in POWERS}
        self.n = 0

    def read(self,t,image,ball):
        base = self.anchor
        if base.setup is None:
            base.read(t,image,ball)
            return {k:None for k in ROLES}
        r = base.setup[1]
        f = model.predict(base.history,t,r)
        powers = dict(online=float(POWERS[self.weight.argmin()]),linear=1.,display=2.2)
        teach = ball is not None and f is not None and 1.8*r<=ball[1]-base.pause<=5.5*r
        need = POWERS if teach else sorted(set(powers.values()))
        marks = {p:locate(image,base.setup,f,p) if f is not None else None for p in need}
        out = {}
        for name,p in powers.items():
            values = self.history[p]
            out[name] = dict(mark=marks[p],p=p,radius=r,n=len(values),lessons=self.n,
                area=float(np.median(values)) if values else None,weight=self.weight.tolist())
        if ball is not None:
            if teach:
                cost = lesson(image,base.setup,ball)
                if cost is not None:
                    self.weight += cost
                    self.n += 1
                for p,m in marks.items():
                    if m and np.linalg.norm(np.subtract(m['center'],ball[:2]))<=.5*r:
                        self.history[p].append(m['area'])
            base.history.append((t,ball))
        return out
