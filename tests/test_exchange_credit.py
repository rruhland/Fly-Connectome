from scripts.continual import exchange_credit as exp
from scripts.continual.exchange_credit_score import change, compare


def test_comparison_charges_a_lost_pair_and_retains_the_denominator():
    def point(n):
        return dict(hits=n, first_change=dict(b=12))
    def stats():
        return dict(setups=[3, 3, 3, 3], movement=dict(measured=dict(fast=2)))
    rows = [dict(seed=i, level=level, a=point(a), b=point(b))
            for i,(level,a,b) in enumerate([(.62, 1, 2), (.62, 1, 0), (None, 0, 1)])]
    s = compare(rows, dict(a=stats(), b=stats()), 'a', 'b')
    assert s['net']==0 and s['lost_pair']==[0] and s['gained']==[1] and s['changed']==[0,1]


def test_only_issued_motion_marks_a_change():
    a = dict(trace=[dict(i=3, issued=[2]), dict(i=4, issued=[0])])
    b = dict(trace=[dict(i=3, issued=[2], encoder=[1]), dict(i=4, issued=[2])])
    assert change(a,a) is None and change(a,b)==4


def test_all_arms_share_law_and_releases():
    for player in exp.PLAYERS:
        archive = exp.path(1, player)
        with exp.setup(1, player, [], []) as src:
            assert src.play.path(1) == archive
            offers = [item[0] for item in src.play.offers(1)]
            assert [v[0]['seed'] for v in offers] == [155510+j for j in exp.run.OFFERS]
            assert [v[1] for v in offers] == [.62]*6+[None]
            assert (src.MODE=='local') == (player=='instant')
