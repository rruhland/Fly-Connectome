"""Offline experiment with motor response priors across independent attempts."""
import numpy as np

from .bounce_travel import Travel


def median(paths,weights):
    order = np.argsort(paths,axis=0)
    mass = np.take_along_axis(weights,order,axis=0).cumsum(axis=0)
    index = (mass>=mass[-1]/2).argmax(axis=0)
    return paths[order[index,np.arange(paths.shape[1])],np.arange(paths.shape[1])]


class Retained(Travel):
    """Keep response preferences, never positions, velocities or pending goals."""
    def __init__(self,prior=None):
        super().__init__()
        self.penalty = np.zeros_like(self.loss)
        if prior is not None:
            prior = np.asarray(prior,float)
            if prior.shape!=self.loss.shape or not np.isfinite(prior).all():
                raise ValueError("Expected a finite response bank")
            self.penalty = np.clip(prior-prior.min(axis=0),0.,1.6)

    def preference(self,*,rotate=False):
        # At most 5 log odds from earlier attempts. Halve their influence
        # every four new feedback intervals after the initial reading.
        penalty = np.roll(self.penalty,1,axis=1) if rotate else self.penalty
        return self.loss+penalty*2.**(-max(0,self.samples-1)/4)

    def export(self):
        return self.preference()

    def forecasts(self,target,lag):
        paths = self.paths(target,lag)[-1]
        fresh = self.weights()
        def distribution(cost):
            w = np.exp(-(cost-cost.min(axis=0))/.32)
            return w/w.sum(axis=0)
        carried = distribution(self.preference())
        swapped_prior = distribution(self.preference(rotate=True))
        # Discount all three prior preferences when today's observations
        # favor different dynamics. No load identity or change flag enters.
        extra = (self.loss*(carried-fresh)).sum()
        trust = np.exp(-max(0.,extra)/.32)
        adaptive = trust*carried+(1.-trust)*fresh
        return dict(travel=(fresh*paths).sum(axis=0),
                    retained=(carried*paths).sum(axis=0),
                    median=median(paths,fresh),retained_median=median(paths,carried),
                    swapped=(np.roll(carried,1,axis=1)*paths).sum(axis=0),
                    swapped_prior=(swapped_prior*paths).sum(axis=0),
                    adaptive=(adaptive*paths).sum(axis=0))
