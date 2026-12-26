"""CL1389. Learn only from the active portion of earlier drops for pitch control."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import arm_profile as arm, return_check as panel
from .return_check import new as player

ROOT = Path('artifacts/cl1389_local_pitch')
MODES = ('local','frozen','clock','home')
base_setup = player.setup


def state(profile):
    return profile.model.w.reshape(3,8)[:,:3].sum(1).tolist()


@contextmanager
def setup(g):
    with base_setup(g):
        profile = arm.Profile()
        episode = player.play.episode
        @contextmanager
        def trial(engine,*args):
            mode = player.MODE
            center = mode!='home'
            body = state(profile)
            tape = []
            origin = None
            age = None
            def send(header,sample):
                nonlocal origin,age
                if header and not header.get('pause'):
                    header = dict(header,local=dict(response=body,center=center))
                if sample is not None and 'delay' in sample:
                    age = sample['delay'] if mode in ('clock','home') else .040
                    sample = dict(sample,delay=age)
                out = engine(header,sample)
                if header and not header.get('pause'):
                    origin = np.array(out['origin'][1:4])
                if sample is not None and out['started']:
                    tape.append((sample['now'],np.subtract(out['issued'][1:4],origin),out['encoder']))
                return out
            with episode(send,*args) as result:
                initial = result[0]
                initial.update(local_body=body,local_center=center)
                yield result
                assert age is not None
                initial['local_ms'] = 1000*age
            if len(tape)>=2 and mode!='frozen':
                profile.follow([((t-tape[0][0])*1000,tuple(u),tuple(np.subtract(q,tape[0][2])))
                                for t,u,q in tape])
        with patch.multiple(player.play,SCRIPT='local_pitch',episode=trial):
            yield


@contextmanager
def setting(name):
    with panel.setting('neutral'),patch.multiple(player,MODE=name,ROOT=ROOT,setup=setup):
        yield player


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setting(MODES[slot//4]) as run:
        run.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(slot%4):
            run.play.generate(slot%4)
