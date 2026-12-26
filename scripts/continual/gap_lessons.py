"""CL1290. Use an inferred paddle position for post-drop learning only."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import track_loss as prior_loss, face_gap, paddle_future_score as source
from .track_loss import previous,play,player,desk,camera_carry,changing_clock,HEIGHTS,LEVEL,level,prior

ROOT = Path('artifacts/cl1290_gap_lessons')
ROLES = ('carry','fixed_map','held_center')
KEYS = dict(carry='online',fixed_map='frozen',held_center='hold')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Feedback:
    def __init__(self):
        self.session = face_gap.Session(json.loads(face_gap.PRIOR.read_text()))

    def infer(self,trace,origin):
        record = source.convert(dict(trace=trace,prefix=dict(origin=origin)),0.)
        return self.session.drop(json.loads(json.dumps(record,allow_nan=False)))['events']


def fill(marks,events,key):
    # Existing scale is carried for shape compatibility. The feedback uses
    # only center coordinates and the held ball radius.
    copies = []
    estimates = {e['stamp']:e['estimate'][key] for e in events if e['target'] is None and e['estimate']}
    start = next((m['gate']['read'] for m in marks if m['gate']['verified']),None)
    last = None
    for m in marks:
        if m['face']:
            last = m['face']
        elif start is not None and last is not None:
            point = estimates.get(m['gate']['stamp']-start)
            if point is not None:
                m = dict(m,face=[*point,last[2]])
        copies.append(m)
    return copies


@contextmanager
def setup(g):
    with prior_loss.setup(g):
        initial,inner = play.Calibration,play.episode
        class Calibration(initial):
            def __init__(self,role):
                super().__init__('face')
                self.model = Feedback()
                self.method_key = KEYS[role]
        state = {}
        @contextmanager
        def episode(engine,g,item,last,learner):
            trace = []
            def observe(header,sample):
                result = engine(header,sample)
                if sample is not None:
                    trace.append(dict(obs=sample,started=result['started'],encoder=result['encoder'],issued=result['issued']))
                return result
            with inner(observe,g,item,last,learner) as out:
                yield out
            state.update(key=learner.method_key,events=learner.model.infer(trace,out[0]['prefix']['origin']))
        original = play.throw.learn
        def teach(marks,slope):
            return original(fill(marks,state['events'],state['key']),slope)
        with (patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Calibration,episode=episode),
              patch.object(play.throw,'learn',teach)):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setup(slot):
        play.generate(slot)
