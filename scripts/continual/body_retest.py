"""CL560. Matched replication of the static survey with new releases."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import roll_prior as fit
from .roll_prior import job,study,source

ROOT = Path('artifacts/cl560_body_retest')
ROLES = ('online','frozen','cold','hold')
RELEASES = (((.006,-.004,.261),(-.029,.019,.021)),((-.006,.004,.242),(.029,-.019,-.021)))


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    h,k = divmod(i,2)
    config = dict(paddle_mass=(1.19,1.13)[h],delay_steps=(3,2)[h],friction=(.93,1.15)[h],
                  gain=(.95,.982)[h],damping=(1.045,.96)[h],drag=(1.075,.915)[h])
    return ('high','shifted')[h],(-1,1)[k]*(1.07,.84)[h],(RELEASES[h],(config,2))


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    if role=='hold':
        return make('hold',*args)
    step = fit.original(survey,'static',make,*args)
    p = step.__self__.player
    if role=='cold':
        p.model = study.snapshot.achieved_motion.Policy(p.stride)
    p.learn = role!='frozen'
    return step


def run(i):
    launch = job.run
    def compare(k,folder,roles,fn,extra):
        return launch(k,folder,ROLES,fn,(*extra,Path(__file__),Path(fit.__file__)))
    with patch.object(job,'run',compare),patch.multiple(source,ROOT=ROOT,transform=transform,condition=condition):
        source.run(i)


if __name__=='__main__':
    run(int(sys.argv[1]))
