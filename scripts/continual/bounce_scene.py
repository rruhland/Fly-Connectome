"""Table camera registration from background texture, independent of the arm."""
import cv2
import numpy as np


IDENTITY = np.eye(2,3)


def local_map(matrix,point):
    """Project a point and return the local image Jacobian."""
    mapped = matrix@np.array([*point,1.])
    if not np.isfinite(mapped).all() or abs(mapped[2])<1.e-6:
        raise ValueError("Unresolved table projection")
    xy = mapped[:2]/mapped[2]
    return xy,(matrix[:2,:2]-np.outer(xy,matrix[2,:2]))/mapped[2]


def normalize(transform,ball,blade,shape):
    """Map raw observations to the keyframe. Keep preview pixels untouched."""
    if transform.shape==(3,3):
        if ball is not None:
            xy,j = local_map(transform,ball[:2])
            ball = (*xy,float(ball[2]*np.sqrt(abs(np.linalg.det(j)))))
        if blade is None:
            return ball,None,None
        blade,j = local_map(transform,blade)
        return ball,blade,None if shape is None else j@shape@j.T
    linear = transform[:,:2]
    shift = transform[:,2]
    if ball is not None:
        xy = linear@ball[:2]+shift
        ball = (*xy,float(ball[2]*np.linalg.norm(linear[0])))
    if blade is not None:
        blade = linear@blade+shift
    if shape is not None:
        shape = linear@shape@linear.T
    return ball,blade,shape


class Scene:
    """Register each frame to a fixed keyframe, avoiding accumulated drift.

    Most of the arm travels in the lower half of the table view. Distribute
    corners across the upper field and require inliers in separate regions.
    A new reference starts a new generation of marks.
    """
    def __init__(self):
        self.key = None
        self.generation = 0
        self.misses = 0
        self.orb = cv2.ORB_create(nfeatures=450,edgeThreshold=10,fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)

    def _features(self,gray):
        kp,desc = self.orb.detectAndCompute(gray,None)
        return np.array([k.pt for k in kp],np.float32),desc

    def _tracking_image(self,gray):
        return gray

    def _set(self,gray):
        pts = cv2.goodFeaturesToTrack(gray,110,.009,9,blockSize=5)
        if (pts is None or len(pts)<12 or
                np.any(np.ptp(pts[:,0],axis=0)<[.30*gray.shape[1],.22*gray.shape[0]])):
            # A featureless wall still supports the original desk view.
            # Never combine raw and previously stabilized observations.
            if self.key is not None:
                self.generation += 1
                self.key = None
            return IDENTITY.copy()
        self.key = gray
        self.points = pts
        self.kp,self.desc = self._features(gray)
        self.misses = 0
        self.generation += 1
        return IDENTITY.copy()

    def _fit(self,observed,reference):
        if len(observed)<10:
            return None
        mat,mask = cv2.estimateAffinePartial2D(observed,reference,method=cv2.RANSAC,
                                              ransacReprojThreshold=1.6,maxIters=250)
        if mat is None or not np.isfinite(mat).all():
            return None
        support = mask.ravel().astype(bool)
        if support.sum()<max(10,.40*len(reference)):
            return None
        spread = np.ptp(reference[support],axis=0)
        if spread[0]<.30*self.key.shape[1] or spread[1]<.22*self.key.shape[0]:
            return None
        if not .78<np.linalg.norm(mat[0,:2])<1.26 or abs(mat[0,1])>.22 or mat[0,0]<.7:
            return None
        mat[:,2] *= 2.
        if np.max(np.linalg.norm((mat-IDENTITY)@self.corners,axis=0))<1.75:
            return IDENTITY.copy()
        return mat

    def locate(self,image):
        h,w = image.shape[:2]
        gray = cv2.cvtColor(cv2.resize(image[:int(h*.60)],(w//2,int(h*.30)),
                                       interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        if self.key is None or self.key.shape!=gray.shape:
            self.corners = np.array([[0,w,0,w],[0,0,h,h],[1,1,1,1]])
            return self._set(gray)
        # Discard high-residual tracks before robust geometric fitting.
        moved,status,error = cv2.calcOpticalFlowPyrLK(self.key,self._tracking_image(gray),self.points,None,
                                                       winSize=(19,19),maxLevel=3)
        good = (status.ravel()==1)&(error.ravel()<24.)
        mat = self._fit(moved[good,0],self.points[good,0])
        if mat is None and self.desc is not None:
            kp,desc = self._features(gray)
            if desc is not None:
                matches = [m for m in self.matcher.match(self.desc,desc) if m.distance<54]
                if len(matches)>=10:
                    mat = self._fit(kp[[m.trainIdx for m in matches]],self.kp[[m.queryIdx for m in matches]])
        if mat is not None:
            self.misses = 0
            return mat
        self.misses += 1
        if self.misses>=3:
            return self._set(gray)
        return None

    def observe(self,image,ball,blade,shape):
        transform = self.locate(image)
        if transform is None:
            ball = blade = shape = None
        else:
            ball,blade,shape = normalize(transform,ball,blade,shape)
        return dict(scene=self.generation,transform=transform,texture=self.key is not None,
                    ball=ball,blade=blade,shape=shape)
