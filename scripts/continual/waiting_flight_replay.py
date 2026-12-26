"""CL1637. Reissue the live motor from delivered marks and gate evidence.

The camera detectors and release decisions are held fixed. Commands, actuator,
sensed position, learned profiles, physics and contacts are regenerated.
"""
from contextlib import contextmanager
import gzip
import json
from unittest.mock import patch

from . import waiting_flight as run


def replay(rows,g,mode,condition=run.condition):
    regenerated = []
    with condition(g,mode,[]) as src:
        play = src.play
        episode = play.episode
        offers = iter(rows)

        @contextmanager
        def wrap(*args):
            with episode(*args) as data:
                record = next(offers)
                stream = iter(record['detections'])

                class Images:
                    def __init__(self,rig,sensor,seed,model):
                        assert seed==record['seed']
                        self.item = next(stream,None)

                    def read(self,now,sample,overlay=None):
                        while self.item and self.item['gate']['read']<=now:
                            d = self.item
                            self.item = next(stream,None)
                            assert d['gate']['read']==now and d['gate']['stamp']<=now
                            yield dict(stamp=d['gate']['stamp'],face=d['face'],ball=d['ball'],
                                       recorded=d['gate']),d['wrist']

                def observe(self,mark,wrist,now):
                    gate = mark['recorded']
                    self.allowed = gate['verified']
                    return gate

                with (patch.object(play.sim.play,'Images',Images),
                      patch.object(play.sim.motor.motion.Identity,'observe',observe)):
                    yield data
                assert next(stream,None) is None

        with (patch.object(play,'episode',wrap),
              patch.object(play.sim.play,'save',lambda _,r:regenerated.extend(r))):
            play.generate(g)
    assert len(rows)==len(regenerated) and not next(offers,None)
    for r,s in zip(rows,regenerated,strict=True):
        copy = json.loads(json.dumps(s,allow_nan=False))
        # These three annotations depend on pixels, upstream of the replay.
        expected = {k:v for k,v in r.items() if k not in ('leveling','fall','visibility')}
        if copy!=expected:
            for a,b in zip(r['trace'],copy['trace'],strict=True):
                assert a==b,(r['seed'],a['i'],[k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)])
            raise AssertionError((r['seed'],[k for k in expected.keys()|copy.keys() if expected.get(k)!=copy.get(k)]))
    return sum(len(r['trace']) for r in rows)


def load(g,mode):
    return json.loads(gzip.decompress(run.path(g,mode).read_bytes()))
