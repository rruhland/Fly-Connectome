"""Supply TT954 cue lookup omitted from the TT956 runner before first trial."""
from pathlib import Path
import sys
from . import tt956_motion_planes as T

if __name__=='__main__':
    T.key = T.V.key
    T.run(int(sys.argv[1]))
