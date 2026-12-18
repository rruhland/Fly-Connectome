"""Audit CL435/438 histories, velocities, transmission schedules and outcome counts."""
from pathlib import Path
import numpy as np
from .ball_effect_score import load,measure
from . import response_drop as study


def main():
    for root,roles in ((study.bus.ROOT,['online','frozen','cold']),(study.ROOT,study.ROLES)):
        total = 0
        for role in roles:
            for i in range(4):
                d = load(root/f'{role}-{i}.json.gz')
                ref = load(study.bus.ROOT/f'online-{i}.json.gz')
                assert all(d[k]==ref[k] for k in ('case','profile_sha256','intervals'))
                total += d['cpu']
                r = d['record']
                n,rise,_ = measure(r)
                assert not r['stats']['invalid']
                q = np.array([v[1] for v in r['history']])
                peak = np.abs(np.rad2deg(q[3:]-q[:-3])*20).max(0)
                np.testing.assert_allclose(peak,d['peak50'])
                tick = index = 0
                for j,u in enumerate(r['tape']['actions']):
                    if j==tick:
                        tick += d['intervals'][index%len(d['intervals'])]
                        index += 1
                    else:
                        assert not any(u)
                print(role,i,n,round(rise*100,2),round(max(peak),1),r['stats']['censored'])
        print(root,round(total,2))


if __name__=='__main__':
    main()
