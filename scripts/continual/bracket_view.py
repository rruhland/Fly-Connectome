"""A simulated wrist-camera bracket, and a separate public image detector."""
from contextlib import contextmanager
from unittest.mock import patch
import cv2
import numpy as np

from . import desk_cameras as camera, unseen_mount


@contextmanager
def mount(angle,design):
    # Painter coordinates in the rigid gripper frame. Side camera only.
    # A dark servo shell, two pale jaw edges and the offset camera bracket.
    paint = camera.paint
    undo = unseen_mount.rotation(-angle)
    y,z,width,brightness = design
    light = (brightness,brightness-1,brightness-4)
    base = (181,182,180)
    dark = (34,36,35)
    def poly(x,points,col):
        return np.array([(x,a,b) for a,b in points])*.001,col
    def box(x,a,b,c,d,col):
        return poly(x,[(a,b),(c,b),(c,d),(a,d)],col)
    def screw(x,a,b,r):
        return poly(x,[(a+r*u,b+r*v) for u,v in camera.CIRCLE[::4]],dark)
    pieces = [
        box(9,y-53,-16,y-1,16,dark),
        poly(14,[(y-8,-10),(-98,-11),(-91,1),(-110,9),(y-8,13)],base),
        box(16,y-40,-22,y-11,21,base),
        screw(17,y-34,12,2.6),screw(17,y-34,-13,2.6),
        poly(12,[(y-21,11),(y-13,z+8),(y+4,z+7),(y+17,9)],light),
        box(14,y-width,z-14,y+width,z+14,light),
        box(15,y+width-5,z-10,y+width+2,z+10,(45,47,46)),
        box(10,y+width+1,z-7,y+width+12,z+7,dark),
        screw(16,y-5,z+6,1.7),screw(16,y-5,z-6,1.7)]
    ends = np.cumsum([len(a) for a,_ in pieces])[:-1]
    model = np.concatenate([a for a,_ in pieces])
    def draw(image,lens,rig,frame):
        paint(image,lens,rig,frame)
        if lens.height!=480:
            return
        R = frame.rotation@undo
        pix = lens.project(frame.base+model@R.T)
        if pix is not None:
            for pts,(_,color) in zip(np.split(pix,ends),pieces,strict=True):
                camera.polygon(image,pts,color)
    with patch.object(camera,'paint',draw):
        yield


def detect(image,face):
    if face is None:
        return
    x,y,r = face
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    _,mask = cv2.threshold(gray,78,255,cv2.THRESH_BINARY_INV)
    n,_,stats,centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i in range(1,n):
        a,b,w,h,size = map(int,stats[i])
        u,v = centers[i]
        if not (1.35*r<abs(u-x)<3.7*r and abs(v-y)<1.55*r and
                .12*r<w<.45*r and .14*r<h<.45*r and .65<w/h<1.5 and size>.025*r*r and size>.5*w*h
                and min(a,b,gray.shape[1]-a-w,gray.shape[0]-b-h)>1):
            continue
        # Require contrast at the edge. Use a local background-subtracted
        # intensity centroid for subpixel displacement under shutter blur.
        zone = gray[b-2:b+h+2,a-2:a+w+2].astype(float)
        weight = np.maximum(0,90.-zone)
        if weight.sum()<size*9:
            continue
        u = a-2+weight.sum(axis=0)@np.arange(w+4)/weight.sum()
        v = b-2+weight.sum(axis=1)@np.arange(h+4)/weight.sum()
        candidates.append([float(u),float(v)])
    if len(candidates)==1:
        return candidates[0]
