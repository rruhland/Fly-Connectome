"""Do not require a device, network, renderer or compiler to validate the file."""
from base64 import b64decode
from hashlib import sha256
import json
import re

from scripts.continual import practice_arm145 as p


def test_standalone_matches_inputs():
    assert p.pinned(p.BUILD)["source"]==sha256(p.generate().encode()).hexdigest()
    html=p.APP.read_text()
    assert html==p.render()
    module=re.search(r'id="module">([^<]+)</script>',html)[1]
    data=re.search(r'id="dataset">([^<]+)</script>',html)[1]
    assert b64decode(module,validate=True)==p.BINARY.read_bytes()
    assert json.loads(data)==json.loads(p.lab.BUNDLE.read_bytes())


def test_verification_contains_ui_and_exact_replay():
    checks=p.pinned(p.SCORE)["checks"]
    assert checks["ui"]["network"]==0 and checks["ui"]["widths"]>=5
    assert checks["ui"]["rejected"]>=5
    r=checks["verified"]
    assert r["contacts"]>3500 and r["intervals"]>50000
    assert r["drops"]==1152 and r["frames"]>1000000 and r["worst"]<1.e-8


def test_page_io_contract():
    html=p.render()
    assert "connect-src 'none'" in html and "default-src 'none'" in html
    assert not re.search(r'<[^>]*\s(?:href|src|action|formaction|poster)=',html,re.I)
    program=p.APP_JS.read_text()+p.IMPORT.read_text()+p.engine()
    assert not re.search(r"\b(?:fetch|navigator|XMLHttpRequest|localStorage|sessionStorage|"
                         r"WebSocket|indexedDB|innerHTML|eval|postMessage|sendBeacon|Worker)\b",program)
    assert 'personalCourt143.histories(' in program and 'readyPath144.review(' in program


def test_import_does_not_need_simulator_session():
    assert len(p.engine().split("this.capture="))==2
    assert p.APP.stat().st_size<2*1024*1024
