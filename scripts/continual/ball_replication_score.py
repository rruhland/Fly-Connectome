"""CL791. Decide the independent replication before pooling evidence."""
import json
from time import process_time
from . import repeated_ball_score as primary, ball_replication as panel


def grade(g):
    assert len({r['seed'] for r in g['plain']})==72
    d=primary.grade(g,streams=8)
    e=d['repeats']['effect']
    check=d.pop('passed')
    trim=e['triple']-max(e['streams'])
    passed=(check and e['triple']>=6 and trim>0 and sum(x>0 for x in e['streams'])>=4
            and d['full']['effect']['triple']>=2)
    return dict(d,history_trim=trim,passed=passed)


if __name__=='__main__':
    start=process_time()
    g,h=primary.load(panel=panel,streams=8)
    d=dict(grade(g),groups=g,hashes=h)
    for k in ['initial','surprise','repeats','restored','full','low','high']:
        print(k,*[(r['mae_ms'],r['pair'],r['triple'],r['all_active']) for r in d[k]['scores'].values()])
    print('Advance',d['passed'])
    (panel.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print('CPU',process_time()-start)
