"""CL548. Cross two acquisition histories without changing movement code."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import recent_table as study
from .recent_table import job, prior, views

ROOT = Path('artifacts/cl548_component_exchange')
ROLES = ('older_inverse','older_effect')


def transform(role, make, *args):
    if role == 'older_inverse':
        step = study.transform('older',make,*args)
        with np.load(study.MODEL) as z:
            step.__self__.player.effect = z['effect']
    elif role == 'older_effect':
        step = study.transform('recent',make,*args)
        with np.load(study.split.DATA) as z:
            step.__self__.player.effect = study.split.fit(z,'split')
    else:
        raise ValueError(role)
    return step


def run(slot):
    files = (Path(__file__),Path(study.__file__),Path(views.__file__),Path(study.split.__file__),
             Path(study.reflex.__file__),study.MODEL,study.ROOT/'fit.json',study.ROOT/'results.json')
    with patch.dict(views.RIGS,dict(zip(('high','shifted'),study.RIGS))), patch.object(
            prior,'condition',study.condition):
        job.run(slot,ROOT,ROLES,transform,files)


if __name__=='__main__':
    run(int(sys.argv[1]))
