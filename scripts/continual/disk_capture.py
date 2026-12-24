"""CL897. New desk camera combinations with the CL896 movements."""
import json
from pathlib import Path
import sys
from time import process_time

from . import empty_translation as job
from .disk_practice import ROOT, MODES


def cases():
    for i in range(36):
        for mode in MODES:
            yield i+1100, ('nominal', 'shifted', 'wide')[i//12], mode


def run(slot):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = [job.record(*args) for args in list(cases())[slot::4]]
    files = [*job.paths(), Path(__file__), ROOT/'PROTOCOL.md']
    data = dict(rows=rows, cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):job.audit.digest(f) for f in files})
    (ROOT/f'views-{slot}.json').write_text(json.dumps(data, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(int(sys.argv[1]))
