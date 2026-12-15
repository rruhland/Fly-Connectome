"""Area, angular area and angular aspect of a wrist RGB blade mask."""
import numpy as np


def features(mask):
    height,width = mask.shape
    y,x = np.nonzero(mask)
    if len(y)<250 or y.min()==0 or y.max()==height-1 or x.min()==0 or x.max()==width-1:
        return None
    focal = .5*height/np.tan(np.deg2rad(62.))
    v = np.column_stack(((x+.5-width/2)/focal,(y+.5-height/2)/focal,np.ones(len(x))))
    inv = 1./np.linalg.norm(v,axis=1)
    rays = v*inv[:,None]
    weight = inv**3
    axis = weight@rays
    axis /= np.linalg.norm(axis)
    flat = rays-(rays@axis)[:,None]*axis
    eig = np.linalg.eigvalsh(flat.T@(weight[:,None]*flat))
    if eig[-2]<=0:
        return None
    return np.array([len(x),weight.sum()/focal**2,np.sqrt(eig[-2]/eig[-1])])
