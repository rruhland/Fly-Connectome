"""Keep native play and command replay in separate interpreters."""
import sys
from . import tt1652_live_strokes as L


def run(stage,mode,slot='0'):
    assert mode in L.MODES
    with L.study():
        if stage=='play':
            L.G.run(mode,slot)
        elif stage=='verify':
            L.G.witness(mode)
        else:
            raise ValueError(stage)


if __name__=='__main__':
    run(*sys.argv[1:])
