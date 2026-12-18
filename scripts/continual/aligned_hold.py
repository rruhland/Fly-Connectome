"""CL569. Retain the same initial quantized reference across every controller."""
from pathlib import Path
import sys
from unittest.mock import patch
from .passive_start import ROOT,job,source,study,prior


def transform(survey,role,make,*args):
    if role!='aligned':
        raise ValueError(role)
    step = prior.transform(survey,'online',make,*args)
    return lambda x,q:step(None,q)


def run(i):
    launch = job.run
    def compare(k,folder,roles,fn,extra):
        return launch(k,folder,('aligned',),fn,(*extra,Path(__file__),Path(prior.__file__),
            Path(prior.fit.__file__),ROOT/'ALIGNMENT.md'))
    with patch.object(job,'run',compare),patch.multiple(source,ROOT=ROOT,transform=transform,condition=prior.condition):
        source.run(i)


if __name__=='__main__':
    run(int(sys.argv[1]))
