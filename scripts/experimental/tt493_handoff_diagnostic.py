"""Separate a late risk veto from incorrect signed-action ranking without retuning either."""
import numpy as np

from . import tt493_handoff_fit as f, tt493_handoff_window as t
from .tt4_transfer_trial import _read,_write,_hash


def run():
    p=_read(f.CUT);z=_read(f.RESULT);L=z['late']['native_rows'];D=[]
    if len({x['id'] for x in p['ordinary_cues'] if all(x['cue'].values())})<4:return None
    for a in L:
        c=a['case'];i=c['id'];x=c['cue'][t.LATE]['key'];q=f.fit(p['ordinary_cues'],L,i);d=f.Decision(q);v=np.asarray(q['choices'])@f.pack(x)
        D.append(dict(id=i,leg=c['leg'],originally_legal=c['pay'],
                      physically_wins=[j for j,b in enumerate(a['branches']) if not b['pay'][0] and b['power'][1]],
                      observed_risk=d.probability(x),signed_expected_gain=v.tolist(),issued_option=d.index(np.asarray(x)),
                      asks_if_otherwise_coherent=int(np.argmax(v))))
    s=dict(source=_hash(f.RESULT),release_excluded=True,after_physical_acquisition_no_fit_changes=True,rows=D)
    _write(t.ROOT/'descriptive-decision-audit.json',s);return s


if __name__=='__main__':run()
