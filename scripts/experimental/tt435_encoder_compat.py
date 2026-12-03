"""Read the five-axis legacy encoder prior in the six-channel fresh ledger.

Legacy pulses calibrated the five actuated axes only. Their omitted read-only
sixth channel contributes zero to the measured control-response penalty. Fresh
streams retain all six measured encoder channels. Padding the old rows changes
no initial effect loss or computation with the original prior.
"""
from argparse import ArgumentParser

from . import tt435_sequential_effects as t

Effect=t.Effect


class Compatible(Effect):
    def __init__(self,history,body):
        super().__init__(history,[dict(r,dq=[*r['dq'],0.]) if len(r['dq'])==5 else r for r in body])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('course','held'));p.add_argument('--core',type=int,default=2)
    a=p.parse_args()
    t.Effect=Compatible
    t.session('carried',a.stage,a.core)
