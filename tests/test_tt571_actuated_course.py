from pathlib import Path

import numpy as np

from scripts.experimental import tt571_actuated_course as A, tt571_consolidation as C


def test_all_new_and_protected_launches_excluded_from_the_fit_roots():
    p=A.check();roots={r['id']for r in p['acquisition']}
    held={x['card']['id']for r in p['retention']for x in A._read(Path(r['source']))['points']}
    fresh,online=(set(map(int,d['fingerprints']))for d in p['deck'].values())
    assert len(roots)==48 and not roots&held
    assert not (roots|held)&(fresh|online) and not fresh&online
    for w in A.WIDTHS:
        for k in ('paid','net'):
            assert sum(r['group']=='balanced' and r['width']==w and r['archived']==k for r in p['acquisition'])==6


def test_only_available_physical_following_labels_enter_pair_credit():
    def result(legal,powered,next_legal,scorable=True):
        return dict(scorable=scorable,target=dict(legal=legal,powered=powered,next_legal=next_legal))

    no=result(False,False,None);winner=result(True,False,None);a=result(True,True,True);b=result(True,True,False)
    assert C.grade(no,winner)==1. and C.grade(a,no)==-1.
    assert C.grade(a,winner)==0. and C.grade(winner,b)==0.
    assert C.grade(a,b)==-C.REV and C.grade(b,a)==C.REV
    assert C.grade(a,result(False,False,None,False)) is None


def test_zero_signed_effect_does_not_teach_an_extra_response():
    p=np.eye(4);p[:,0]=1.
    b=C.ridge(p,np.zeros(4))
    np.testing.assert_array_equal(b['beta'],np.zeros(4))
