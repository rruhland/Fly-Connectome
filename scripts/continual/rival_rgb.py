"""CL1962. Inclination of a far racket via a public 640x480 overhead RGB view."""
import numpy as np


def inclination(rgb):
    """Read a silhouette without tracking state, masks or object coordinates."""
    import cv2
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
        raise ValueError("expected 640 by 480 RGB")
    gray = cv2.inRange(rgb,(19,19,19),(92,97,110))
    # Ignore the posts outside the playing area. Reject the blue edge drapes.
    gray[:,:95] = gray[:,545:] = 0
    count,labels,stats,_ = cv2.connectedComponentsWithStats(gray,connectivity=8)
    candidates = []
    for i in range(1,count):
        x,y,w,h,area = map(int,stats[i])
        if w<20 or w>76 or h<3 or h>w+5 or area<35:
            continue
        tile = labels[y:y+h,x:x+w]==i
        col = np.arange(w,dtype=float)-.5*(w-1)
        # The opaque bracket protrudes behind the central part of the rim.
        ix = (np.abs(col)>.22*w)&(np.abs(col)<.48*w)&np.any(tile,axis=0)
        if np.count_nonzero(ix)<10 or abs(np.mean(col[ix]))>.15*w:
            continue
        low = np.argmax(tile,axis=0)
        high = (h-1)-np.argmax(tile[::-1],axis=0)
        thickness = high[ix]-low[ix]+1.
        center = .5*(high[ix]+low[ix])+y
        shape = np.column_stack((np.ones(sum(ix)),col[ix]))
        mid,slope = np.linalg.lstsq(shape,center,rcond=None)[0]
        deviation = np.sqrt(np.mean((center-mid-slope*col[ix])**2))
        candidates.append((abs(w-38.)+.2*deviation,
                           (x+.5*(w-1),float(mid),float(slope),w,float(np.mean(thickness)),
                            float(deviation),area)))
    return min(candidates)[1] if candidates else None
