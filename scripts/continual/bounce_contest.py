"""Choose a well-supported complete paddle over a larger irregular red region."""
import cv2
import numpy as np

from .bounce_desk import blade_candidates, red_mask
from .bounce_rim import recover, support


def contest_face(image):
    mask = red_mask(cv2.GaussianBlur(image,(5,5),0))
    candidates = blade_candidates(mask)
    first = next(candidates,(None,None))
    if first[0] is not None and support(mask,*first)>=48:
        return first
    best = recover(mask,first)
    if best[0] is None or best is not first:
        return best
    # The largest plausible red component can be a clipped second object.
    # Only replace a weak fit with a wider, nearly complete, separate rim.
    span = np.linalg.eigvalsh(best[1])[-1]
    for center,shape in candidates:
        if (np.linalg.eigvalsh(shape)[-1]>1.12**2*span and
                support(mask,center,shape)>=57):
            return center,shape
    return best
