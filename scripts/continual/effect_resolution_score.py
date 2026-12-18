"""CL576. Separate the choice of scale from movement execution."""
from pathlib import Path
from . import effect_resolution as run, free_steering as steer
from .free_steering_score import score,base


def decide(t,c):
    keep = (all(c[k]['benefit'] for k in ('steer','cold_unit'))
            and c['aligned']['gains']==4 and t['unit']>=.8*t['delayed'])
    return dict(viable=keep,passed=keep and c['fixed']['benefit'],scale=run.teach())


if __name__=='__main__':
    score(run,dict(aligned=base,delayed=base,steer=steer),
          ('aligned','delayed','steer',*run.ROLES),'unit',decide,(Path(__file__),))
