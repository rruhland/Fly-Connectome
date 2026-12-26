"""CL1628. Causal translation from background patches in the first delivered side frame."""
import numpy as np

TILES = tuple((x,y) for y in (20,145,270,385) for x in (18,494))
W,H,SEARCH = 128,72,8


def peak(left,mid,right):
    curvature = 2.*mid-left-right
    return 0. if curvature<=1.e-8 else .5*(right-left)/curvature


class Register:
    def __init__(self):
        self.patches = None
        self.last = -float('inf')

    def read(self,stamp,image):
        import cv2
        if not self.last<stamp or image.shape!=(480,640,3):
            raise ValueError('Expected an ordered side image')
        self.last = stamp
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if self.patches is None:
            self.patches = []
            for x,y in TILES:
                tile = gray[y:y+H,x:x+W]
                if tile.std()>=5:
                    self.patches.append((x,y,tile.copy()))
            return image,(0.,0.),len(self.patches)
        shifts = []
        k = SEARCH
        for x,y,tile in self.patches:
            area = gray[y-k:y+H+k,x-k:x+W+k]
            scores = cv2.matchTemplate(area,tile,cv2.TM_CCOEFF_NORMED)
            _,strength,_,(i,j) = cv2.minMaxLoc(scores)
            if strength<.85 or min(i,j)<=0 or max(i,j)>=2*k:
                continue
            u = peak(*map(float,scores[j,i-1:i+2]))
            v = peak(*map(float,scores[j-1:j+2,i]))
            shifts.append((i-k+u,j-k+v))
        if len(shifts)<3:
            return image,None,len(shifts)
        offsets = np.array(shifts)
        agree = offsets[np.linalg.norm(offsets-np.median(offsets,0),axis=1)<.75]
        if len(agree)<3:
            return image,None,len(agree)
        dx,dy = np.median(agree,0)
        if max(abs(dx),abs(dy))<.10:
            return image,(0.,0.),len(agree)
        transform = np.array([[1.,0.,-dx],[0.,1.,-dy]])
        corrected = cv2.warpAffine(image,transform,(640,480),borderMode=cv2.BORDER_REPLICATE)
        return corrected,(float(dx),float(dy)),len(agree)
