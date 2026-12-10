"""Read the frozen TT568 replay report through its row-level field alias."""
import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt568_full_streaks as exam
from .tt4_transfer_trial import _read


def witness_input(path):
    document=_read(path)
    if Path(path)==exam.RESULT:
        for row in document['fresh']['rows']:
            for role in row['roles'].values():
                value=role['max_single']
                if 'max_unbroken' in role and role['max_unbroken']!=value:
                    raise ValueError('Conflicting row-level longest physical point')
                role['max_unbroken']=value
    return document


def run(core):
    # The only change is an in-memory report alias. The independently signed
    # reissue, frozen source pins, enrollment, traces and report bytes do not change.
    with patch.object(exam,'_read',witness_input):
        exam.reissue(core)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core',type=int,default=3)
    run(parser.parse_args().core)
