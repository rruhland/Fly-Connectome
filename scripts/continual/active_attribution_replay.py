"""CL340. Reissue public movements and replay every event in native physics."""
import sys
from .active_attribution import context,replay

if __name__=='__main__':
    slot = int(sys.argv[1])
    with context(slot):
        replay.run(slot)
