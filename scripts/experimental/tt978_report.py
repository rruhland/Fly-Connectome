"""Keep the count of original wins separate from the wins-only policy."""
from unittest.mock import patch
from . import tt978_practice_order as T

def report():
    stats = T.stats
    def named(rows,orders):
        return stats(rows,{k+'_policy':v for k,v in orders.items() if k!='both'} | {'both':orders['both']})
    with patch.object(T,'stats',named):
        T.report()

if __name__=='__main__':
    report()
