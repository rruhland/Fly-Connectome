"""CL280. Control which measurements can affect each estimate."""
import numpy as np
from . import joint_changes as original
from .joint_changes import tool,table

ROLES = ('full','reset','surface','tool','gate','surface_win','surface_fault','tool_win','tool_fault')


class Guarded(table.Memory):
    def read(self):
        theta,active = super().read()
        return (theta if active else np.zeros_like(theta)),active


class Player(original.Player):
    def __init__(self,base,arm,practice,role):
        super().__init__(base,arm,practice,role)
        if role=='gate':
            self.surface = Guarded()
        if role=='full':
            self.check = original.Player(base,arm,practice,'full')

    def choose(self,h,informed=None):
        u,d = super().choose(h,informed)
        if self.role=='full':
            old,ref = self.check.choose(h)
            np.testing.assert_array_equal(u,old)
            assert d==ref
        return u,d

    def write(self,measurement,award):
        if self.role=='full':
            self.check.write(measurement,award)
        if '_' not in self.role:
            return super().write(measurement,award)
        channel,outcome = self.role.split('_')
        allow = bool(award)==(outcome=='win')
        d,f,table_row = self.pending
        self.pending = None
        if measurement is not None and (channel!='surface' or allow):
            self.surface.write(d,measurement-f)
        if channel!='tool' or allow:
            self.tool.observe([(table_row,award)])
