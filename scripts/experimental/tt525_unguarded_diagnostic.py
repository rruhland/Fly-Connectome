"""Audit frozen expected-margin ranking without any admission or confidence rule."""
from argparse import ArgumentParser
from . import tt525_margin_choice as L
from .tt4_transfer_trial import _hash,_read,_write

OUT=L.ROOT/'unguarded-diagnostic.json'

def run():
    old=_read(L.GRADE);matched={r['case']['index']:r for r in _read(L.opt.PAIRS)['rows']}
    rows=[]
    for r in old['held_targets']:
        c=r['case'];source=matched[c['index']]
        if r['diagnostics'] is None:
            rows.append(dict(r,oracle_new_powered_available=False));continue
        options={0.:0.,**{q['dose']:q['predicted_delta'] for q in r['diagnostics']['options']}}
        d=max(options,key=options.get);a={v['dose']:v for v in source['measurements']}
        b,m=a[0.]['signed_landing_slack'],a[d]['signed_landing_slack']
        rows.append(dict(r,selected=d,trial=a[d],
            actual_signed_margin_change=None if b is None or m is None else m-b,
            oracle_new_powered_available=not a[0.]['actual_legal'] and any(v['actual_powered'] for v in a.values())))
    result=dict(frozen_report=_hash(L.GRADE),frozen_parameters=_hash(L.MODEL),pairs=_hash(L.opt.PAIRS),
        algorithm='Choose the largest expected signed landing margin including unchanged stock; discard only the admission gates. No new fit, uncertainty penalty, altered threshold, or new actual games. Each chosen result was physically recorded.',
        targets=rows,summary={kind:L.panel([r for r in rows if r['case']['role']==kind]) for kind in ('independent_hold','family_hold')})
    _write(OUT,L.opt.T.C.servo.util.normalize(result))
    return result

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.parse_args();print(run()['summary'])
