"""CL1672. Exploratory ball state exchange at command rejoin on two neighboring releases."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from .normal_window_score import ROOT, read, pins, cpu_time
from . import normal_window as window, normal_window_audit as audit
from .normal_window import fork


def exchange():
    # The first trajectory supplies the free ball to the other two.
    # Reuse the trajectory output capacity (18 or 19 slots) to encode the rejoin read.
    s = fork.source()
    a = 'double* hits,int limit) {'
    b = 'face=next; n0=n;'
    c = 'for(int i=0;i<n;i++)\n        simulate(s,u+i*5*len,len,out+i*5*limit,limit);'
    assert all(s.count(k)==1 for k in (a,b,c))
    return s.replace(a, 'double* hits,int limit,int donor,V* state) {').replace(b,b+'''
            if(j+1==limit && k==22){
                if(donor==0){state[0]=p; state[1]=v; state[2]=spin;}
                p=state[0]; v=state[1]; spin=state[2];
                hits[(limit-1)*5]=count;
                hits[(limit-1)*5+1]=dot(p-next,n)-.026;
            }
    ''').replace(c, '''V state[3]{};
        for(int i=0;i<n;i++)
            simulate(s,u+i*5*len,len,out+i*5*limit,limit,i,state);''')


def main():
    files = [Path(__file__), Path(fork.__file__), ROOT/'tight.json.gz', window.INPUT, ROOT/'landing.json']
    archive = {r['seed']: r for r in window.cases() if r['player']=='flex'}
    data = {}
    code = exchange()
    with patch.object(fork, 'source', lambda:code), fork.runtime() as observe:
        for a in read('tight.json.gz'):
            if a['mode']!='flex' or a['seed'] not in (166823,166824) or a['i']!=1:
                continue
            r = archive[a['seed']]
            u, end = audit.tapes(r,a), a['last']
            assert 16 < end <= 64 and (u[:,end-1:]==u[0,end-1:]).all()
            worlds = []
            for j in range(3):
                panel = []
                for k in window.timing.TICKS:
                    p = window.timing.desynchronize(r['params'], k)
                    x = observe(p, np.roll(u,-j,axis=0), end)
                    assert (x[:,-1,0]==2).all() and (x[:,-1,1]>.03).all()
                    panel.append(np.roll(x[:,:16], j,axis=0))
                worlds.append(panel)
            h = np.array(worlds)
            lift = h[:,:, :,2,0]*1000
            assert ((h[:,:,:,2,3]>0)&(h[:,:,:,2,3]<r['deadline'])).all()
            o = json.loads((ROOT/'landing.json').read_text())['data'][str(a['seed'])]
            span = np.stack([lift.min(1), lift.max(1)], -1).round(4)
            np.testing.assert_array_equal(span[np.arange(3),np.arange(3)],o['contacts'][1]['lift'])
            data[a['seed']] = dict(lift=span.tolist(), powered=(lift>50).sum(1).tolist(),
                                   read=end, ms=(r['params'][107]+end)*1000/30)
            print(a['seed'], data[a['seed']])
    with (ROOT/'exchange.json').open('x') as f:
        json.dump(dict(data=data,pins=pins(files),cpu=cpu_time()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
