"""CL2102. Offline counterfactual support spacing on an existing flat blade."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import blade_feedback93 as pilot
from .blade_feedback93 import bank, panel, trial, rig, play, delivery, c

ROOT = Path("artifacts/cl2102_support_span")
PLAN = ROOT/"PROTOCOL.md"
VARIANTS = ("original", "wide", "ideal", "partial", "rigid")
DESK = (19.590118237217073, 4.82564550784612, .33)
FRACTION = dict(original=0., wide=.8, ideal=1., partial=.4)


def support(mode, name, *, damping_exponent=.5):
    """Series spring model. The third entry scales modal participation, not stiffness."""
    w,d,g = mode
    if not (0 < w < 100 and 0 < d < 50 and 0 <= g <= 1 and 0 <= damping_exponent <= 1):
        raise ValueError("unsupported response")
    if name == "rigid":
        return 1., 1., 0.
    k = 1./(1.-.75*FRACTION[name])
    if k == 1.:
        return mode
    decay = d*k**damping_exponent
    return np.sqrt((w*w+d*d)*k-decay*decay), decay, g


@dataclass(frozen=True)
class Clock:
    delay: float = .007602
    jitter: float = 0.
    phase: int = 0

    def __post_init__(self):
        if not (0 <= self.jitter < self.delay <= 1/30-self.jitter and self.phase in range(17)):
            raise ValueError("invalid receipt timing")

    def at(self, j):
        return self.delay+self.jitter*(((j*7+self.phase)%17)-8)/8.

    def exchange(self):
        """Same feedback and receipts as CL2087 with a bounded delay sequence."""
        s = trial.s

        def issue(actor, observation):
            request = actor.predict(observation)
            u = np.rint(np.array(request.change)/s.session.TICK)
            ref = np.asarray(observation.ref)+u*s.session.TICK
            writes = bool(u.any())
            j = round(observation.time*30)
            ack = observation.time+self.at(j)
            receipt = s.stream.Receipt(tuple(ref), ack, writes, not writes, False, False, True)
            actor.accept(receipt)
            return request, receipt

        return patch.object(s, "issue", issue)


@lru_cache(maxsize=1)
def library():
    """Temporarily specialize the simulation. Reuse two otherwise inactive mode slots."""
    code = rig.earlier.once(rig.source(), "blade84::models[motor.kind]",
        "blade84::Spec{s.modes[0].w,s.modes[0].d,s.modes[0].g,.220,true,true}")
    code = rig.earlier.once(code, "motor.begin(u);", """
        if(!preparing){
            const auto& clock=s.modes[1];
            motor.receipt=clock.w+clock.d*(((j*7+int(clock.g))%17)-8)/8.;
        }
        motor.begin(u);""")
    with patch.object(rig, "source", lambda:code):
        return compile_library()


compile_library = rig.library.__wrapped__


def configure(params, mode, clock):
    p = params.copy()
    if p.shape != (192,) or p[107] != 0.:
        raise ValueError("expected one stationary lane")
    p[128:131] = mode
    p[133:136] = clock.delay,clock.jitter,clock.phase
    return p


def rescore(p, kernel, config, commands, stance, end):
    """Reissue identical references through expiry. Continue holding for 500 ms."""
    arena = rig.Court(p, kernel, stance, **config)
    u = np.array(commands)[None]
    tape = np.concatenate((u[:,:end],np.repeat(u[:,max(0,end-1):max(0,end-1)+1],15,axis=1)),axis=1)
    samples = arena.advance(tape,dense=True)[0].reshape(-1,26)
    active = samples[:end*22]
    hits = c.contacts(active)
    heights = play.lift.common_heights(active,c)
    valid = active[active[:,c.CLOSING]>0]
    rest = np.vstack((arena.start if not end else active[-1:],samples[end*22:]))
    return dict(score=play.lift.streak(hits,heights,.045), strict=play.lift.streak(hits,heights,.05),
                events=[[float(v) for v in (h[3],h[0],h[2],peak[1],x[16],x[17],x[c.FLEX],h[6])]
                        for h,peak,x in zip(hits,heights,valid,strict=True)],
                face_hold_mm=float(1000*np.abs(np.diff(rest[:,8])).sum()),
                peak_flex_mm=float(1000*np.abs(active[:,c.FLEX]).max(initial=0.)))


def play_one(agent, weights, frozen, p, kernel, camera, config, clock):
    target = agent.pose.propose()
    actor = lambda: play.player(agent.motor,weights,target)
    with clock.exchange():
        row, received = trial.play_one(p,kernel,camera,target,config,actor())
        check, commands = trial.audit.audit.audit.reissue(row["log"],actor())
    assert check == received and commands == row["command"]
    u = np.vstack([np.zeros(3),np.asarray(commands)[:,1:4]])
    assert np.max(abs(u+target))<=34 and np.max(abs(u))<=34
    v = np.diff(u[:1+row["end"]],axis=0)
    assert np.max(abs(v),initial=0)<=8
    assert np.max(abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))),initial=0)<=4
    assert not np.any(np.diff(u[row["end"]:],axis=0))
    if not frozen:
        agent.commit(row,received,target)
    record = rescore(p,kernel,config,commands,target,row["end"])
    assert record["score"] == row["combined"] and record["strict"] == row["combined50"]
    record.update({k:row[k] for k in ("start","end","late","active","issued","measured","coast",
                                      "held_axes","stance","reason")})
    record.update(action=sha256(np.array(commands,dtype="<i2").tobytes()).hexdigest(),
                  trace=sha256(np.array(row["observed_pitch"],dtype="<f8").tobytes()).hexdigest(),
                  reads=len(commands), reading=received is not None)
    return record, commands


def files():
    return bank.sources()|play.sample.sources()|{PLAN,Path(__file__),panel.fit.OUT,
           *(Path(m.__file__) for m in (pilot,panel,panel.reader,panel.fit,panel.app.memory,
             trial.audit, trial.audit.audit, trial.audit.audit.audit, play.lift,
             play.sample.dev.cameras.optics, play.sample.reviewed.IMAGES))}


def run():
    t = process_time()
    practice,old,weights = panel.load()
    data = {name:[] for name in VARIANTS}
    with patch.object(rig,"library",library):
        for i in range(8):
            params,kernel,make,config = panel.source("shared",i)
            agents = {name:panel.Agent("carry",practice,old) for name in VARIANTS}
            clock = Clock()
            for j,x in enumerate(params):
                for name,agent in agents.items():
                    p = configure(x,support(DESK,name),clock)
                    r,commands = play_one(agent,weights,False,p,kernel,make(j),config,clock)
                    if name == "original":
                        original = commands,r["stance"],r["end"]
                    fixed = rescore(p,kernel,config,*original)
                    data[name].append(dict(r,i=i,j=j,fixed=fixed["score"]))
            print(i,{k:[sum(r["score"]>=n for r in a) for n in (1,2,3)]
                      for k,a in data.items()},round(process_time()-t,2),flush=True)
    for k,expected in (("original",[36,0,0]),("rigid",[41,10,0])):
        assert [sum(r["score"]>=n for r in data[k]) for n in (1,2,3)] == expected
    delivery.store(ROOT/"pilot.json.gz",dict(pins=delivery.pins(files()),groups=data,cpu=process_time()-t))


if __name__ == "__main__":
    run()
