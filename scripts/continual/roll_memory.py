"""CL555. Calibrate and update a one-dimensional interaction memory."""
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np
from . import cause_grid_score as reader
from .cause_grid import job,views,prior,study,split,mount,reflex

ROOT = Path('artifacts/cl555_roll_memory')
FIT = reader.fit.ROOT/'results.json'
ROLES = ('continue','static','blind','baseline','hold')
RELEASES = (((.004,-.003,.245),(-.024,.011,-.01)),((-.004,.003,.258),(.024,-.011,.01)))


def condition(k):
    if k not in range(4):
        raise ValueError(k)
    rig,side = divmod(k,2)
    cfg = dict(paddle_mass=(1.125,1.21)[rig],delay_steps=(2,4)[rig],friction=(1.25,.85)[rig],
               gain=(.965,.933)[rig],damping=(.98,1.05)[rig],drag=(.94,1.09)[rig])
    return ('high','shifted')[rig],(-1,1)[side]*(.91,1.18)[rig],(RELEASES[rig],(cfg,2))


class Bias:
    def __init__(self,arm,q,angle,scale,learn):
        axis = reader.roll_increment(arm,q,1.)
        self.axis = axis/np.linalg.norm(axis)
        self.amount = float(reader.roll_increment(arm,q,angle)@self.axis)
        self.scale,self.learn = scale,learn
        self.history = []
        self.previous = None

    def read(self,t,deadline,v,n):
        speed = self.scale*max(.25,-v@n)
        if (self.learn and self.previous is not None and t>self.previous and deadline>self.previous+5):
            across = v-n*(v@n)
            residual = (across@self.axis)/self.speed
            self.amount = float(np.clip(self.amount+residual/(3+len(self.history)),-.05,.05))
            self.history.append((t,self.amount))
        self.speed,self.previous = speed,deadline
        return self.axis*self.amount*speed


def transform(survey,role,make,*args):
    if role in ('baseline','hold'):
        return prior.transform(role,make,*args)
    if role not in ROLES:
        raise ValueError(role)
    step = prior.transform('baseline',make,*args)
    player = step.__self__.player
    angle = survey['visible'][0] if survey['visible'] and role!='blind' else 0.
    scale = sum(json.loads(FIT.read_text())['coefs'][1])
    player.bias = Bias(player.arm,np.asarray(survey['q']),angle,scale,role!='static')
    original = player.update
    def update(packet):
        original(packet)
        player.cue += player.bias.read(player.tick,player.deadline,packet[2],player.axis)
    player.update = update
    return step


def run(k):
    from scripts.experimental import tt19_so101 as body
    from . import achieved_drop as base
    rig,angle,settings = condition(k)
    setup = study.trials.worlds
    write = base._write
    report = {}
    def worlds(stack,source,case,profile,name):
        assert name==rig
        with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(angle)):
            a,b,guard = setup(stack,source,case,profile,name)
        a.reset(case.seed)
        q = job.sensor.encoder(a.arena.joints[:5].copy())
        fit = mount.measure(a.rgb()['left'],a._lenses['left'],q,study.snapshot.restore().arm)
        report.update(visible=fit,q=q.tolist())
        return a,b,guard
    def save(path,d):
        write(ROOT/f"{d['role']}-{k}.json.gz",dict(d,twist=angle,survey=report))
    with (patch.object(study.trials,'worlds',worlds),
          patch.dict(views.RIGS,dict(zip(('high','shifted'),prior.RIGS))),
          patch.object(job.prior,'condition',lambda _:settings),patch.object(base,'_write',save)):
        job.run(k,ROOT,ROLES,lambda *args:transform(report,*args),(
            Path(__file__),Path(body.__file__),Path(prior.__file__),Path(mount.__file__),Path(reader.__file__),
            Path(views.__file__),Path(split.__file__),Path(reflex.__file__),split.DATA,FIT))


if __name__=='__main__':
    run(int(sys.argv[1]))
