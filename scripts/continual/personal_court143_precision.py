"""Give fractional steering state a common binary precision on the two CPUs."""
from contextlib import contextmanager
from hashlib import sha256
from time import process_time
from unittest.mock import patch
from pathlib import Path
from . import personal_court143 as lab
from .personal_court143 import fast,ROOT

NOTE=ROOT/"PRECISION.md"
CANON=ROOT/"canonical.wasm"
REPORT=ROOT/"precision.json"


def align(source):
    return fast.replace(source,'shift[i]+=slide[i];','''
            // Only the retained steering offset. One part in 2^28 of a count.
            slide[i]=std::nearbyint(slide[i]*268435456.)/268435456.;
            shift[i]+=slide[i];''')


@contextmanager
def common():
    original=fast.body
    fast.native.cache_clear()
    try:
        with patch.object(fast,"body",lambda p:align(original(p))):
            yield
    finally:
        fast.native.cache_clear()


def main():
    cpu=process_time()
    src=align(lab.cpp())
    assert not CANON.exists()
    with patch.multiple(lab,cpp=lambda:src,MODULE=CANON):
        lab.build()
    lab.write(REPORT,dict(cpu=process_time()-cpu,source=sha256(src.encode()).hexdigest(),
                 pins=fast.delivery.pins({Path(__file__),lab.BUILD,NOTE,CANON})))


if __name__=="__main__":
    main()
