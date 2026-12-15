"""CL242. Check the first and subsequent shots using the CL225 partitions."""
from pathlib import Path
from unittest.mock import patch
from . import recall_games as live, arrival_limits as limits


def report():
    with patch.object(limits, 'ROOT', live.ROOT):
        result = limits.report()
    for f in (Path(__file__), Path(live.__file__)):
        result['pins'][str(f.resolve().relative_to(Path.cwd()))] = live.digest(f)
    return result


if __name__=='__main__':
    result = report()
    live._write(live.ROOT/'limits.json', result)
    print(result['players'])
