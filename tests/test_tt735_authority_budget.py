from scripts.experimental import tt735_authority_budget as A


def test_dont_count_faults_rehearsal_already_rewards():
    def row(paid,base,l,e,b):
        return dict(case=dict(paid=paid),base=[0,base,0],late=[[0,l,0]],early=[[0,e,0]],both=[[0,b,0]])
    out = A.summary([row(False,1,1,1,1), row(False,0,1,1,0), row(False,0,0,0,1), row(True,1,0,1,1)])
    assert out==dict(n=4,faults=3,correct=3,matched_faults=2,phases=[1,1,1],union=2,wins_exposed=1)
