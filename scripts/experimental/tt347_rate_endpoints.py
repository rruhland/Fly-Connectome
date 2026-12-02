"""Independent achieved endpoint test of rate versus no rate in TT344 MPC."""
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt344_endpoint_mpc as old, tt344_forward_control as m, tt341_headless_prefix as shared
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt347_departure_rate')
PLAN=ROOT/'endpoint-protocol.json'
ROLES=('recorded','servo','forward_all','forward_q')
FIELDS=('axis_rms_rad','axis_rms_rate_rad_s')


def seal():
    d=old.checked()
    p=dict(pins={str(f):_hash(f) for f in (old.PLAN,old.FIT,old.ROOT/'retro-results.json',Path(__file__))},
           endpoints=d['unseen'],roles=ROLES,
           question='Does the frozen all-transition response actually control endpoint rate on eight separate TT340 '
                    'releases where the endpoint is independently attained and fixed by TT344 before any intervention? '
                    'Retain the original full TT344 weights. The q-only ablation removes only the rate term (not zero '
                    'velocity). All roles share both endpoint goal and original physical replay prefix.',
           evidence='Rate hypothesis supported if actual median terminal rate error is at least 20 percent smaller '
                    'than both servo and q-only and better against both on at least five separately assigned releases. '
                    'Report position without requiring a gain. Preserve ineligible cases. This does not reopen TT344.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists():
        if _read(PLAN)!=dict(p,roles=list(ROLES)):raise ValueError('New terminal-rate assignment changed')
    else:_write(PLAN,p)
    return p


def role(spec,data,name,weights,*args):
    if name!='forward_q':return old.branch(spec,data,name,{},weights,*args)
    with patch.object(m,'RATE_SCALE',float('inf')):
        r=old.branch(spec,data,'forward_all',None,weights,*args)
    r['metrics']['role']=name
    return r


def run():
    shared.check_worker()
    p=seal();folder=ROOT/'endpoints';folder.mkdir(exist_ok=True)
    with np.load(old.FIT,allow_pickle=False) as fp:weights={'all':fp['all']}
    results=[]
    for entry in p['endpoints']:
        i=entry['id'];f=folder/f'{i}.json'
        if 'tick' not in entry:
            results.append(dict(id=i,eligible=False,eligible_clock_count=entry['eligible_clock_count']));continue
        if f.exists():
            a=_read(f)
            if a['protocol_sha256']!=_hash(PLAN) or a['entry']!=entry:raise ValueError('Held endpoint changed')
            results.append(a);continue
        data=old.held_stream(entry);rs={};tic={}
        ct,wt=process_time(),perf_counter()
        with shared.prefix(entry,data) as args:
            sig=shared.state(args[0]);visible=data['archived_reference'][entry['tick']]
            if not np.allclose(visible,args[-1],atol=1e-10,rtol=0):raise ValueError('Actual reference did not reissue exactly')
            for k in ROLES:
                rs[k],tic[k]=shared.serial_child(role,entry,data,k,weights,*args)
                if rs[k]['start_native_sha256']!=sig or shared.state(args[0])!=sig:
                    raise ValueError('Branch parents or exact attained native start differ')
        if not all(x['metrics']['horizon_finished'] for x in rs.values()):raise ValueError('Unfinished physical target')
        if (rs['recorded']['metrics'][FIELDS[0]]>1.e-10 or rs['recorded']['metrics'][FIELDS[1]]>1.e-8):
            raise ValueError('Unseen archival goal is not physically reproduced by its own signed commands')
        ct=process_time()-ct+sum(t['user_s']+t['system_s'] for t in tic.values());wt=perf_counter()-wt
        a=dict(id=i,eligible=True,entry=entry,protocol_sha256=_hash(PLAN),roles=rs,children=tic,total_cpu_s=ct,total_wall_s=wt)
        _write(f,a);results.append(a)
        print('TT347 independent',i,{k:[round(x['metrics'][f],4) for f in FIELDS] for k,x in rs.items()},flush=True)
    used=[r for r in results if r['eligible']]
    med={k:dict(zip(FIELDS,np.median([[r['roles'][k]['metrics'][x] for x in FIELDS] for r in used],axis=0).tolist()))
         for k in ROLES}
    low=lambda goals:goals['forward_all'][FIELDS[1]]<min(goals[k][FIELDS[1]] for k in ('servo','forward_q'))
    paired=[r['id'] for r in used if low({k:x['metrics'] for k,x in r['roles'].items()})]
    gate=len(paired)>=5 and med['forward_all'][FIELDS[1]]<=.8*min(med[k][FIELDS[1]] for k in ('servo','forward_q'))
    out=dict(protocol_sha256=_hash(PLAN),assigned=len(results),eligible=len(used),median=med,rate_both_wins=paired,
             rate_hypothesis_supported=bool(gate),unopened=[r['id'] for r in results if not r['eligible']],
             cpu_s=sum(r['total_cpu_s'] for r in used),wall_s=sum(r['total_wall_s'] for r in used),
             receipts={str(r['id']):_hash(folder/f'{r["id"]}.json') for r in used})
    _write(ROOT/'endpoint-results.json',out)
    print('TT347 independent rate test',out,flush=True)


if __name__=='__main__':run()
