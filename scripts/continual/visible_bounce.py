"""CL298. Delay-compensated direct joints with one optically triggered change."""
import numpy as np
from . import midflight as vision
from .drive_surface import CUT,timing


def follow(start,target,ref,limits,lead,at):
    u = start.copy()
    if at is None:
        return u
    assert at>CUT
    goals = timing.references(target,ref,limits)
    x = timing.references(start[:at],ref,limits)[-1]
    stride,lo,hi = limits[:,:5]
    for i in range(at,len(start)):
        u[i] = np.clip((goals[min(i+lead,len(u)-1)]-x)/stride,-.8,.8)
        x = np.clip(x+u[i]*stride,lo,hi)
    return u


def commands(paths,ref,limits,drive,at):
    programs = []
    for j,p in enumerate([*paths,paths.mean(0)]):
        initial = timing.pursue(p,ref,limits,3*drive,CUT)
        choices = [initial]
        for k,target in enumerate(paths):
            choices.append(initial if j==k else follow(initial,target,ref,limits,3*drive,at))
        programs.append(choices)
    return np.array(programs)
