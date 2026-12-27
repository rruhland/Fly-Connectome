"""CL1825. Preserve the image evidence and complete calibration and test denominators."""
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import release_shadow as study


def read(root):
    return json.loads(gzip.decompress((root/'results.json.gz').read_bytes()))


def test_pairing():
    old,d = read(study.earlier.ROOT),read(study.ROOT)
    for name,rows in d['observations'].items():
        assert len(rows)==8
        for row,ref in zip(rows,old['observations'][name],strict=True):
            for mode in ('original','color'):
                assert [x['hash'] for x in row[mode]]==[x['hash'] for x in ref[mode]]
                assert [x['ball'] for x in row[mode]]==[x['ball'] for x in ref[mode]]
            for mode in study.MODES:
                assert [x['stamp'] for x in row[mode]]==[x['stamp'] for x in row['original']]
                assert [x['physical'] for x in row[mode]]==[x['physical'] for x in row['original']]


def test_oversize_criterion():
    d = read(study.ROOT)
    assert study.util.pins(list(map(Path,d['pins'])))==d['pins']
    for name,rows in d['observations'].items():
        assert d['stats'][name]==study.summarize(rows)
        for k in study.MODES:
            mask = [v for row in rows for v in row[k] if v['early']]
            assert len(mask)==39 and sum(x['ratio']>=1.45 for x in mask)==12


def test_reference_invariance():
    a = [{'ball':[0.,0.,1.]},{'ball':[0.,0.,1.5]}]
    assert study.growth([[{}]*5+a])==[1.5]
    assert study.growth([[{}]*5+a+[{'ball':None}]])==[None]
