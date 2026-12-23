"""Black rubber with red edge tape, viewed from the table camera."""
import cv2
import numpy as np
from .bounce_desk import blade_candidates, red_mask
from .bounce_rim import support


def black_face(image):
    smooth = cv2.GaussianBlur(image,(5,5),0)
    red = red_mask(smooth)
    gray = cv2.cvtColor(smooth,cv2.COLOR_BGR2GRAY)
    # Look for a whole dark ellipse with a red strip just below it.
    # A monitor bezel or an unmarked dark patch is insufficient.
    best = 0
    result = None,None
    for level in (51,72,36):
        mask = cv2.compare(gray,level,cv2.CMP_LT)
        mask[red>0] = 0
        for center,shape in blade_candidates(mask):
            x,y = center
            rx,ry = np.sqrt(np.diag(shape))
            if ry>.68*rx or rx<46:
                continue
            # Sample below the lower half of the fitted ellipse, including
            # the slope of a slightly tilted paddle.
            dx = np.linspace(-.83,.83,25)
            dy = shape[0,1]/rx*dx+np.sqrt(np.linalg.det(shape)*(1-dx**2))/rx
            u = np.rint(x+rx*dx).astype(int)
            v = np.rint(y+dy+np.arange(-3,15)[:,None]).astype(int)
            band = red[v.clip(0,len(red)-1),u.clip(0,red.shape[1]-1)]
            count = int((band.sum(axis=0)>=2).sum())
            if count<10:
                continue
            quality = support(mask,center,shape)
            if quality>=37 and count+quality>best:
                result,best = (center,shape),count+quality
        if best>=75:
            break
    return result
