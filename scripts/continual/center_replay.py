"""CL348. Public reissue and independent native event replay."""
import sys
from .center_play import context,replay

if __name__=='__main__':
    slot = int(sys.argv[1])
    with context(slot,True):
        replay.run(slot%4)
