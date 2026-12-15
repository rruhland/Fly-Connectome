"""CL248. Recall a previous posterior by appearance, without a calibrated image sign."""
from dataclasses import dataclass
import numpy as np
from . import tool_memory as motor


@dataclass
class Entry:
    area: int
    brain: motor.Memory


class Player:
    def __init__(self,model,role):
        self.model = model
        self.role = role
        self.entries = []
        self.history = []
        self.active = None

    def choose(self,forecast,area):
        if self.role in ('alarm','short_alarm','last','plain'):
            area = 1
        if area<=0:
            raise ValueError('missing blade')
        nearest = min(self.entries,key=lambda r:abs(area/r.area-1.),default=None)
        if nearest is None or abs(area/nearest.area-1.)>.05:
            mode = {'short_alarm':'last','plain':'full','alarm':'full','forget':'full'}.get(self.role,self.role)
            nearest = Entry(area,motor.Memory(self.model,mode))
            if self.role=='forget':
                self.entries.clear()
            self.entries.append(nearest)
        self.active = nearest
        h,likelihood = nearest.brain.choose(forecast)
        return h,likelihood

    def record(self,h,table,award):
        self.history.append((self.active,h,table,award))

    def finish(self):
        updates = {}
        for key,h,table,side in self.history:
            updates.setdefault(id(key),[]).append((table,side))
        for key in self.entries:
            if id(key) in updates:
                key.brain.observe(updates[id(key)])
        alarm = (self.role in ('alarm','short_alarm') and any(h!=0 for _,h,_,_ in self.history)
                 and all(side==0 for _,_,_,side in self.history))
        if alarm:
            self.entries.clear()
        self.history.clear()
        return alarm
