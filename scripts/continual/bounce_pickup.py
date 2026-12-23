"""Estimate early pitch response from a completed, acknowledged drop window."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pickup:
    """A dimensionless response estimate. Keep no joint locations across drops."""
    strength: float = 0.
    samples: int = 0

    def __post_init__(self):
        if not 0<=self.strength<=1 or type(self.samples)!=int or self.samples<0:
            raise ValueError("Invalid response estimate")

    def learn(self,rows,active):
        """Credit motion along the first pitch targets, within the first 100 ms.

        Require several commanded axes, a persistent direction and agreeing
        encoder changes. Avoid division by very small commands. The score
        represents a fast launch, not the steady-state servo gain.
        """
        if active is None:
            return self
        window = [r for r in rows if r["sampled"]>=active][:4]
        if len(window)<4:
            return self
        times = np.array([r["sampled"] for r in window])
        if not (.083<=times[-1]-times[0]<=.12 and np.all((np.diff(times)>.016)&(np.diff(times)<.055))):
            return self
        for a,b in zip(window,window[1:]):
            if (a["late"] or not a["wrote"] or not a["sampled"]<=a["ack"]<=b["sampled"] or
                    not np.allclose(a["issued"][:5],b["ref"][:5],rtol=0,atol=1.e-8)):
                return self
        ref = np.asarray(window[0]["ref"][1:4])
        requested = np.degrees(np.asarray([r["issued"][1:4] for r in window[:3]])-ref)
        q = np.degrees([r["q"][1:4] for r in window])
        if not np.isfinite(requested).all() or not np.isfinite(q).all():
            return self
        direction = np.sign(requested[0])
        targets = requested*direction
        valid = (targets[0]>=.16)&(targets[1]>=.34)&(targets[2]>=.34)
        displacement = (q-q[0])*direction
        valid &= (abs(np.diff(q,axis=0))<2.5).all(axis=0)
        if valid.sum()<2:
            return self
        # Short reaction and follow-through should both support the estimate.
        first = displacement[2]/np.maximum(.36,np.minimum(.65,targets[0]))
        follow = displacement[3]/np.maximum(.68,np.minimum(1.6,targets[1]))
        value = float(np.median(np.clip(np.minimum(first,follow)[valid],0.,1.)))
        weight = .75 if self.samples else 1.
        return Pickup(self.strength+weight*(value-self.strength),self.samples+1)

    def blend(self):
        return float(np.clip((self.strength-.30)/.16,0.,1.))
