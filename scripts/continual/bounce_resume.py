"""Refresh the pitch projection during a stroke from completed motor exchanges."""
from .bounce_pitch import response, strength


class Refresh:
    """Keep release handling fixed. Learn once per drop, without a scoring signal."""

    def __init__(self,project,exchanges,*,weaker_only=False):
        self.weaker_only = weaker_only
        self.project = project
        self.exchanges = exchanges
        self.weight = None
        self.index = None

    def __call__(self,action,offset,stride,weight):
        if self.weight is None:
            log,active = self.exchanges()
            if active is not None:
                if self.index is None:
                    # First projection is called before its exchange is logged.
                    self.index = len(log)
                self.weight = strength(response(log[self.index:],active))
        current = weight if self.weight is None else self.weight
        if self.weaker_only:
            current = min(weight,current)
        return self.project(action,offset,stride,current)
