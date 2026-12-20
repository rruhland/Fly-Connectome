from scripts.continual.game_transfer_score import compare


def test_remove_the_same_release_across_both_rigs():
    def measure(d):
        return compare([dict(practice=dict(flights=5),full=dict(flights=5+n,early=dict(early_stereo=True),
                             timing=dict(detected=True))) for n in d],'full')
    assert measure([1,1,0,0]*2)['passed']
    failure = measure([4,1,0,-1]*2)
    assert failure['schedule']==[2,6] and failure['without_best']==0 and not failure['passed']
    assert not measure([2,1,1,1,0,0,0,0])['passed']
