"""RGB-only circular edge fit for bright balls crossing a low-saturation background."""
from types import SimpleNamespace
import numpy as np
from scipy import ndimage

angle = np.arange(64)*2*np.pi/64
RAYS = np.stack((np.cos(angle),np.sin(angle)),axis=1)
STEPS = np.arange(1,90)


def ball(rgb):
    # Bright cores survive a white line merging into the thresholded silhouette.
    h,w = rgb.shape[:2]
    small = rgb[::2,::2]
    mask = (small.min(axis=2)>182) & (np.ptp(small,axis=2)<23)
    labels,n = ndimage.label(ndimage.binary_opening(mask,iterations=3))
    candidates = []
    for k,(y,x) in enumerate(ndimage.find_objects(labels,max_label=n),1):
        size = max(y.stop-y.start,x.stop-x.start)
        if not 7<=size<=90:
            continue
        dy,dx = np.nonzero(labels[y,x]==k)
        if len(dx)<.29*size**2:
            continue
        center = np.array([x.start+dx.mean(),y.start+dy.mean()])*2.
        candidates.append((len(dx),center,size))
    best,score = None,0
    for _,seed,size in sorted(candidates,key=lambda r:-r[0])[:5]:
        center = seed
        radius = float(size)
        for iteration in range(4):
            xy = np.rint(center+RAYS[:,None,:]*STEPS[None,:,None]).astype(int)
            x,y = xy.transpose(2,0,1)
            pixels = rgb[y.clip(0,h-1),x.clip(0,w-1)].astype(float)
            delta = np.linalg.norm(pixels[:,2:]-pixels[:,:-2],axis=2)
            band = max(4.,radius*(.72,.45,.25,.16)[iteration])
            delta *= abs(STEPS[1:-1]-radius)<band
            pos = delta.argmax(1)
            strong = delta.max(1)>45
            pts = xy[np.arange(len(pos)),pos+1][strong]
            if len(pts)<24:
                break
            # Subtract the current center for numerical stability.
            d = pts-center
            fit = np.linalg.lstsq(np.c_[2*d,np.ones(len(pts))],(d*d).sum(1),rcond=None)[0]
            center = center+fit[:2]
            radius = np.sqrt(max(0.,fit[2]+fit[:2]@fit[:2]))
        else:
            if not (6<=radius<=82 and np.all(center>radius) and np.all(center+radius<[w-1,h-1])):
                continue
            support = int((abs(np.linalg.norm(pts-center,axis=1)-radius)<max(2.,.075*radius)).sum())
            if support>=32 and support>score:
                best = SimpleNamespace(center=center,radius=radius)
                score = support
    return best
