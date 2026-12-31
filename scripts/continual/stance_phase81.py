"""Direct joint readout at a changed reference. No simulator or equipment access."""
import numpy as np

from . import sustain75 as phase, field_rates as rates


class Readout(phase.Phase):
    """Start a new sensory state with the CL2075 carry fit, interval writes disabled."""
    def __init__(self,weights,setting):
        super().__init__(weights,phase.Memory(),"frozen")
        self.setting=np.array(setting,float)
        if (self.setting.shape!=(3,) or not np.isfinite(self.setting).all()
            or self.setting[0]!=0 or self.setting[1]!=self.setting[2]
            or np.max(np.abs(self.setting))>16 or not np.array_equal(np.rint(self.setting),self.setting)):
            raise ValueError("Expected the existing bounded posture adjustment")

    def read(self,ref,rate,*observations):
        intended=super().read(ref,rate,*observations)
        # The phase readout already protected travel from the settled local reference.
        # Preserve the original absolute travel and braking room too.
        issued=rates.bound(np.asarray(intended),np.asarray(ref)+self.setting,np.asarray(rate))
        return issued.tolist()
