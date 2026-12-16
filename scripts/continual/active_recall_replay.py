"""CL330. Public reissue followed by independent native streak verification."""
import sys
from .active_recall import run

if __name__=='__main__':
    run(int(sys.argv[1]),proof=True)
