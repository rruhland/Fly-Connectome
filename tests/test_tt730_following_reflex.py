from scripts.experimental import tt730_following_reflex as T


def test_spoiling_too_many_old_wins_stops_extension():
    def row(a,b):
        return dict(case=dict(paid=a),grades=[[0,a],[0,b]])
    cases = [row(True,True)]*96+[row(False,True)]*3+[row(True,False)]
    assert T.stats(cases)['advance']
    assert not T.stats(cases[1:])['advance']
