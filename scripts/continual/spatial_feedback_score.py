"""CL650. Validate calibration chronology and actual native outcomes."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import moving_forecast_score as audit, spatial_feedback as job
from .spatial_feedback import ROOT,ROLES,short,optics


def measure(games,role):
    fit = job.Calibration()
    errors,changes = [],[]
    for i,g in enumerate(games):
        stream = [o[1] for p in g['points'] for o in p['obs']]
        if role=='reset':
            fit = job.Calibration()
        for j,r in enumerate(g['requests']):
            row = r['optics']
            if 'spatial' not in row:
                continue
            a,t = row['spatial'],r['tick']
            assert row['length']>4 and not row['changes']
            assert a['n']==fit.n
            gain = {'full':np.ones(2),'reverse':-np.ones(2)}.get(role,fit.read())
            np.testing.assert_array_equal(gain,a['gain'])
            changes.append(dict(game=i,request=j,won=j<g['returns'],**a))
            f = np.array(r['choice']['f'][:2])
            dx = optics.cam.flight(stream[t+a['tick']],True)[0][:2]-f
            np.testing.assert_array_equal(dx,a['dx'])
            if 'at' in a:
                at,y = optics.cam.measurement(stream[t:t+a['at']+1])
                assert at==a['at']>a['tick']
                dy = y[:2]-f
                np.testing.assert_array_equal(dy,a['dy'])
                errors.append([dy,dy-dx,dy-dx*gain])
                if role in ('calibrated','reset'):
                    fit.update(dx,dy)
    return dict(changes=changes,n=len(errors),mae_mm=(np.abs(errors).mean(axis=0)*1000).tolist())


def report():
    start = process_time()
    files = audit.sources(ROOT)|{Path(__file__),Path(job.__file__)}
    games,summary,details = {},{},{}
    cpu = 0.
    for i,k in enumerate(ROLES):
        games[k],cost = audit.verify(ROOT,k,i,files,body='carry')
        cpu += cost
        details[k] = measure(games[k],k)
        d = summary[k] = audit.describe(games[k])
        print(k,d['scores'],d['total'],d['median'],details[k]['n'],np.round(details[k]['mae_mm'],2))
    games['twice'],_ = audit.verify(short.ROOT,'twice',1,files)
    assert audit.compare(games['calibrated'],games['reset'])['rows'][0]['change'] is None
    summary['twice'] = audit.describe(games['twice'])
    contrasts = {k+'_'+v:audit.contrast(games,k,v) for k,v in (('calibrated','twice'),('full','twice'),
                        ('calibrated','full'),('calibrated','reset'),('calibrated','reverse'))}
    audit.save(ROOT,files,start,cpu,summary=summary,details=details,contrasts=contrasts)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
