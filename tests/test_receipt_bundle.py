from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from scripts.continual import receipt_bundle as bundle


def test_portable_members():
    with ZipFile(bundle.TARGET) as archive:
        files = bundle.inputs()
        expected = set(files)|{'replay.py','scripts/__init__.py','scripts/continual/__init__.py'}
        assert sorted(archive.namelist())==sorted(bundle.NAME+'/'+k for k in expected)
        for member,source in files.items():
            assert archive.read(bundle.NAME+'/'+member)==source.read_bytes()


def test_pins_and_repeat_build():
    results = json.loads((bundle.ROOT/'results.json').read_text())
    for path,digest in results['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    assert bundle.build()==bundle.TARGET.read_bytes()


def test_extracted_reader_and_reimport():
    result = bundle.check(bundle.TARGET.read_bytes())
    assert result['proposals']==[23,23]
    assert result['lessons']==['learned','learned']
