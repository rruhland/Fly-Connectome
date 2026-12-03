"""Encode NumPy account counters without changing the sealed TT454 method."""
from . import tt454_observed_interaction as t
from .tt431_archive_io import write


if __name__=='__main__':
    t._write=write
    t.run()
