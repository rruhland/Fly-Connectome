"""Build hand motion controls in memory. No raw camera pixels in output logs."""
import cv2
import numpy as np

from .ready_views import PersistentStreak


def hands(folder):
    """Local held table views. Separate the fingers from the orange disk."""
    if folder is None:
        return []
    results = []
    for path in sorted(folder.glob("*.npy")):
        frame = np.ascontiguousarray(np.load(path, allow_pickle=False)[0,:,:,::-1])
        mark = PersistentStreak().locate(0., frame)
        if mark is None:
            continue
        x, y, r = mark
        if r < 13 or y < 5*r or y > frame.shape[0]-2*r:
            continue
        scale = 18./r
        transform = np.array([[scale,0.,54.-x*scale],[0.,scale,90.-y*scale]])
        patch = cv2.warpAffine(frame, transform, (109,127))
        # These recordings have a grey wall behind the hand. Only the
        # offline renderer uses this segmentation, never the detector.
        u,v = np.meshgrid(np.arange(109)-54, np.arange(127)-90)
        mask = ((patch[:,:,1]<151) & (patch[:,:,0]<148) & (u*u+v*v>20**2) & (v<6))
        if mask[:63,25:84].mean() < .2:
            continue
        results.append(layer(patch, mask.astype(np.uint8)))
    if not results:
        raise ValueError("No held grip patches")
    return results


def layer(patch, mask):
    alpha = cv2.GaussianBlur(mask.astype(np.float32),(5,5),.9)
    return np.dstack((patch*alpha[:,:,None], alpha))


def fingers(seed):
    rng = np.random.default_rng(seed)
    hand = np.zeros((127,109,3),np.uint8)
    color = np.array([105.,123.,160.])*rng.uniform(.52,1.31)
    cv2.ellipse(hand,(63,6),(49,46),0,0,360,color.tolist(),-1)
    for sign in (-1,1):
        x = 54+sign*rng.integers(17,26)
        cv2.line(hand,(x,30),(54+sign*20,80),color.tolist(),rng.integers(9,17).item())
        cv2.line(hand,(x-2,50),(x+3,51),(.72*color).tolist(),2)
    return layer(hand, np.uint8(hand[:,:,2]>0))


def place(image, patch, center, radius, *, smear=0., turn=0.):
    """Composite before the ball render, integrating approximate vertical blur."""
    x,y = center
    width = int(4*radius)
    left,top = max(0,int(x)-width),max(0,int(y)-2*width)
    roi = image[top:int(y)+width,left:int(x)+width]
    if not roi.size:
        return
    transform = cv2.getRotationMatrix2D((54,90),turn,radius/18.)
    transform[:,2] += [x-left-54,y-top-90]
    ink = cv2.warpAffine(patch,transform,roi.shape[1::-1])
    if smear>=2:
        ink = cv2.blur(ink,(1,round(smear)))
    roi[:] = ink[:,:,:3]+(1.-ink[:,:,3:4])*roi
