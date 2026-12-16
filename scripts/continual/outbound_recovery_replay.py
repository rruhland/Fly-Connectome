"""CL338. Replay each new session in a second native world."""
import sys
from .outbound_recovery import context,replay

if __name__=='__main__':
    index = int(sys.argv[1])
    with context(index):
        replay.run(index%4)
