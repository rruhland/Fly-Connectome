"""CL275. Public decision and direct motion. Practice supplies one fixed stroke."""
import numpy as np
from . import arrival_clock as cam,pose_recall as path


def begin(earned,legal,packet):
    return bool(earned and legal and packet is not None and
                -.15<packet[0]<0 and packet[1]<.8 and packet[4]>2.5)


def windup(ref,limits):
    return np.minimum(ref[:5]+.8*15*limits[0,:5],limits[2,:5])


def accept(first):
    return first is not None and first[2]<1.04 and first[3]>0.


def motion(exemplar,packet,reference,limits):
    goal,rate,depth = exemplar
    f = cam.flight(packet)[0]
    t = path.project(f,np.array([depth]))[2].item()
    return path.motion(goal,rate,t*60,reference,limits,32),t*60


def prepare(exemplar,ref,limits,n):
    goal,rate,_ = exemplar
    return path.motion(goal,rate,100.,ref,limits,n)
