"""CL638. The two positive roll conditions must also use the left camera pair."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import scatter,survey_steering as job


def run(i):
    launch = scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,(*extra,Path(__file__)))
    with patch.object(scatter,'run',left):
        job.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
