"""Prespecified secondary advancement for a mixed protected validation result."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt431_reward_feedback as t
from .tt4_transfer_trial import _hash,_read,_write

RULE=t.ROOT/'secondary-protocol.json'
ALT=t.ROOT/'secondary-model.json'
DECISION=t.ROOT/'promotion.json'


def seal():
    if RULE.exists():return _read(RULE)
    if any(t.ROOT.glob('generation-*.json.gz')):
        raise ValueError('Secondary rule must be sealed before the first optimization result')
    p=dict(protocol=_hash(t.PLAN),implementation=_hash(Path(__file__)),
           priority='Never replace a verified protected primary champion with a secondary model.',
           evaluation='If and only if no registered protected champion survives, take the archived generation-proposed '
                      'candidate with the largest net powered-answer gain over original in the fixed six-case validation. '
                      'Require positive net and at least two distinct new genuinely powered answers. Break ties by more '
                      'powered gains, lower lost paid-or-powered count, earlier generation. Consider only the same eight '
                      'already proposed candidates, no new fitting or sweep. Test its frozen map in all paired fresh games '
                      'once, explicitly label the validation losses and this secondary advancement.')
    _write(RULE,p);return p


def choose():
    p=seal();state=_read(t.BEST)
    if p['protocol']!=_hash(t.PLAN) or p['implementation']!=_hash(Path(__file__)):
        raise ValueError('The secondary rule changed after training')
    if not state['full_course']:raise ValueError('Wait for all original prescribed training')
    if state['application_eligible']:
        x=dict(route='protected primary',model=str(t.BEST),generation=state['selected_gen'])
    else:
        orig=_read(t.ROOT/'zero-physical.json.gz')['rows'][-len(t.seal()['source_roles']['validate']):]
        ends=[]
        for stage in state['generations']:
            path=t.ROOT/f'generation-{stage["g"]}.json.gz'
            if _hash(path)!=stage['sha256']:raise ValueError('Different physically realized candidate')
            v=_read(path);a=v['against_original'];net=a['answer']-sum(x['answer'] for x in orig)
            if net>0 and a['gain']>=2 and all(not q['censored'] for q in v['validation']):
                ends.append(((net,a['gain'],-a['loss'],-stage['g']),v))
        if ends:
            score,selected=max(ends,key=lambda o:o[0]);g=selected['generation']
            x=dict(route='secondary positive-net validation',model=str(ALT),generation=g,exact_validation=selected['against_original'],
                   net_powered_gain=score[0])
            _write(ALT,dict(**{k:v for k,v in state.items() if k not in ('application_eligible','weights','selected_gen','validation')},
                            original_training_state=_hash(t.BEST),secondary_rule=_hash(RULE),
                            application_eligible=True,weights=selected['chosen'],selected_gen=g,
                            validation=selected['against_original']))
        else:x=dict(route='do not advance',model=None)
    y=dict(primary=_hash(t.BEST),secondary_protocol=_hash(RULE),**x)
    _write(DECISION,y);print('TT431 sealed-model decision',y,flush=True);return y


def assess(role):
    p=choose();selected=p['model']
    if selected is not None:
        with patch.object(t,'BEST',Path(selected)):
            if role=='report':return t.report()
            return t.held(role)
    if role=='report':return t.report()
    return None


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('run',choices=('seal','choose','zero','trained','report'))
    q=a.parse_args().run
    if q=='seal':seal()
    elif q=='choose':choose()
    else:assess(q)
