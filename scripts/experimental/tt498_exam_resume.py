"""Use Path objects for the sealed TT498 native exam, without changing its roster or policy."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt498_physical_course as course
from .tt4_transfer_trial import _hash, _write


def run(cores):
    # Fix the filename type, not the implementation or the archived plan.
    original=course.batch
    def typed(file,jobs,cores,tag):
        if file==course.EXAM:
            jobs=[(*j[:-1],None if j[-1] is None else Path(j[-1])) for j in jobs]
        return original(file,jobs,cores,tag)
    receipt=dict(protocol=_hash(course.DECK),source=_hash(Path(__file__)),
                 first_attempt='Model loader received str from exam job and asked for Path.suffix. No completed exam arm existed.',
                 repair='Keep the exact protocol source, model hashes, arithmetic, scores, and sealed job keys. Normalize only the pathname transport.')
    _write(course.ROOT/'exam-path-repair.json',receipt)
    with patch.object(course,'batch',typed):return course.exams(cores)


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('--cores',type=int,nargs='+',default=[2,4]);q=s.parse_args();run(q.cores)
