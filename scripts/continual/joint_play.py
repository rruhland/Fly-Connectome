"""CL417. Per-joint reference correction using the gap after a reach."""
import numpy as np
from . import pulse_feedback as motor

ROLES = ('none','learn','scalar','shuffle','supplied','moving','ordinary','ordinary_learn')


def evidence(q,ref,u,limits):
    final = ref+limits[0,:5]*u.sum(axis=0)
    return np.abs(motor.sensor.encoder(final)-motor.sensor.encoder(q))


def pursue(ref,limits,nominal,radius):
    # Maintain separate desired, issued and estimated delivery histories.
    stride = limits[0,:5]
    target = issued = expected = ref
    commands = []
    for u in nominal:
        target = target+stride*u
        delta = target-expected
        request = np.where(abs(delta)<1e-12,issued,target+np.sign(delta)*radius)
        action,issued = motor.issue((request-issued)/stride,issued,limits)
        expected = np.clip(expected,issued-radius,issued+radius)
        commands.append(action)
    return np.stack(commands)


def options(gap,moving,plain,supplied):
    zero = np.zeros(5)
    return (zero,gap,np.full(5,np.median(gap)),np.roll(gap,1),supplied,moving,zero,plain)
