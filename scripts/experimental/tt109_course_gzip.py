"""Single-member gzip checkpoints for one append-only TT42 point ledger."""

import json
import zlib


def _encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def _edges(document):
    before, after = {}, {}
    target = before
    for key, value in document.items():
        if key == "rows":
            target = after
        else:
            target[key] = value
    head = _encode(before)[:-1] + (b"," if before else b"") + b'"rows":['
    tail = b"]" + (b"," if after else b"") + _encode(after)[1:] + b"\n"
    return head, tail


def _replace(path, pieces):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        for piece in pieces:
            stream.write(piece)
    temporary.replace(path)


class CourseGzip:
    """Cache the compressed prefix of completed rows owned by one runner.

    Already committed row contents must stay immutable. The runner neither
    exposes its document to hooks nor modifies old rows. Key ordering and fresh
    metadata are taken from the current document, never from a saved suffix.
    """

    def __init__(self):
        self.rows = None
        self.refs = []
        self.head = None

    def write(self, path, document):
        rows = document["rows"]
        head, tail = _edges(document)
        if (rows is not self.rows or head != self.head or len(rows) < len(self.refs)
                or any(old is not new for old, new in zip(self.refs, rows))):
            self.rows = rows
            self.refs = []
            self.head = head
            self.pending = zlib.compressobj(level=9, wbits=31)
            self.compressed = bytearray(self.pending.compress(head))
        for row in rows[len(self.refs):]:
            encoded = _encode(row)
            self.compressed.extend(self.pending.compress((b"," if self.refs else b"") + encoded))
            self.refs.append(row)
        finalizer = self.pending.copy()
        closed = finalizer.compress(tail) + finalizer.flush()
        _replace(path, (self.compressed, closed))
        return closed

    def snapshot(self, path, closed):
        """Reuse the immediately preceding finalized bytes for a twin path."""
        _replace(path, (self.compressed, closed))
