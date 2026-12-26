"""CL1555. Active transfer to sudden direction changes with varying impact response."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import flight_band as band, impact_material as material, impact_law as law, sliding_drop
from .flight_band import baseline, job

ROOT = Path('artifacts/cl1555_flight_switch')
PLAYERS = ('plus','zero','minus')
PANELS = ('constant','both')
FIRST = 155501
HEIGHTS = np.random.default_rng(155500).integers(211,259,size=(4,9)).tolist()
OFFERS = (0,1,2,3,4,5,8)
FRAME = 'uniform'


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    assert 0<=g<4 and j in OFFERS
    sign = 1 if (g>=2) ^ (j in (2,3)) else -1
    rng = np.random.default_rng(1555000+seed)
    return sign*rng.uniform(.036,.106),np.r_[sign*rng.uniform(23.,36.),rng.uniform(-4.,4.,2)]


def path(g,panel,player):
    return ROOT/f'{panel}-{player}-{g}.json.gz'


@contextmanager
def physics(panel,records):
    """Instrument only actual impacts. The CL1293 friction step uses the new impulse."""
    parent = sliding_drop.BASE
    original = parent.move
    settings = law.calibration(panel,.62,2.,0.)

    def move(self,dt,gravity,previous,current,t):
        nominal = self.elasticity
        face, before = self.rig.face(current), self.rig.face(previous)
        n, n0 = current.rotation[:,2], previous.rotation[:,2]
        v = self.velocity.copy()
        if gravity:
            v[2] -= 9.81*sliding_drop.physics.INTERVAL/20
        delta = self.ball+v*dt-face
        accepted = False
        if (self.ball-before)@n0 >= .026 and delta@n < .026:
            radius = np.linalg.norm(delta-n*(delta@n))
            closing = ((face-before)@n-delta@(n-n0))/dt-v@n
            if radius<=.076 and closing>0:
                assert nominal==.62
                self.elasticity = material.apparent(settings,closing,radius)
                accepted = True
        count = len(self.hits)
        try:
            output = original(self,dt,gravity,previous,current,t)
            if len(self.hits)>count:
                assert accepted and len(self.hits)==count+1
                records.append(dict(time=t, radius=radius, closing=closing,
                    coefficient=self.elasticity, impulse=float((self.velocity-v)@n)))
            return output
        finally:
            self.elasticity = nominal

    with patch.object(parent,'move',move):
        yield


@contextmanager
def condition(g,panel,player,receipts,contacts):
    original = baseline.config

    @contextmanager
    def environment(name):
        with original(name), patch.multiple(job,FIRST=FIRST,HEIGHTS=HEIGHTS,OFFERS=OFFERS,
                launch=launch,level=lambda g,j:None if j==8 else .62):
            yield

    with (patch.object(baseline,'config',environment),patch.object(band,'path',lambda g,c,m:path(g,panel,m)),
          physics(panel,contacts),band.condition(g,FRAME,player,receipts) as src):
        yield src


def generate(g):
    files = [Path(__file__),ROOT/'PROTOCOL.md',job.JS,*(Path(x.__file__) for x in
       (sliding_drop,sliding_drop.physics,baseline,job,job.base,job.camera,job.host,band,material,law))]
    batches = {}
    for panel in PANELS:
        data = batches[panel] = {}
        for player in PLAYERS:
            target = path(g,panel,player)
            assert not target.exists()
            frames, contacts = [], []
            with condition(g,panel,player,frames,contacts) as src:
                files.extend([src.play.PRIOR,Path(src.play.throw.__file__),Path(src.play.throw.arc.__file__)])
                src.play.generate(g)
            assert len(frames)==len(OFFERS) and contacts
            files.append(target)
            data[player] = dict(frames=frames,contacts=contacts)
            print(g,panel,player,len(contacts),job.base.cpu(),flush=True)
    with (ROOT/f'cost-{g}.json').open('x') as f:
        json.dump(dict(cpu=job.base.cpu(),pins=job.law.source.pins(files),receipts=batches),f)
        f.write('\n')


if __name__=='__main__':
    generate(int(sys.argv[1]))
