"""Wire format used between SurgKit and its worker processes.

A message is a tree of ``dict`` / ``list`` / ``str`` / numbers / ``bool`` /
``None`` in which NumPy arrays and ``bytes`` may appear anywhere.  It is sent
as one frame::

    b"SKT1" | u32 header length | u64 body length | header (JSON) | body

The header holds the tree with every array replaced by a small descriptor; the
body is the arrays' raw memory, concatenated.  The format needs nothing but
the standard library and NumPy on either side, never executes anything it
receives (unlike pickle), and does not care which Python or NumPy version the
peer runs, which is the whole point: the peer is usually a different
environment.
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, List, Tuple

import numpy as np

MAGIC = b"SKT1"
PROTOCOL_VERSION = 1
_PREFIX = struct.Struct("!4sIQ")
_TAG = "__surgkit__"

#: Refuse frames larger than this many bytes (a corrupted length would
#: otherwise make the receiver allocate without bound).
MAX_FRAME_BYTES = 8 * 1024 ** 3


class ConnectionClosed(ConnectionError):
    """The peer closed the connection."""


class ProtocolError(ValueError):
    """A frame or a message could not be encoded or decoded."""


def _pack(obj: Any, buffers: List[Any]) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject or obj.dtype.kind == "V":
            raise ProtocolError("arrays of dtype {} cannot be sent".format(obj.dtype))
        arr = np.ascontiguousarray(obj)
        # A flat byte view: sendable without a copy, and valid for empty and
        # zero-dimensional arrays, which memoryview.cast() rejects.
        buffers.append(arr.reshape(-1).view(np.uint8))
        return {
            _TAG: "ndarray",
            "dtype": arr.dtype.str,
            "shape": list(arr.shape),
            "buffer": len(buffers) - 1,
        }
    if isinstance(obj, np.generic):
        return _pack(obj.item(), buffers)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        buffers.append(bytes(obj))
        return {_TAG: "bytes", "buffer": len(buffers) - 1}
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise ProtocolError("dict keys must be str, got {!r}".format(key))
            if key == _TAG:
                raise ProtocolError("the key {!r} is reserved".format(_TAG))
            out[key] = _pack(value, buffers)
        return out
    if isinstance(obj, (list, tuple)):
        return [_pack(value, buffers) for value in obj]
    raise ProtocolError("objects of type {} cannot be sent".format(type(obj).__name__))


def _unpack(obj: Any, buffers: List[memoryview]) -> Any:
    if isinstance(obj, dict):
        tag = obj.get(_TAG)
        if tag == "ndarray":
            dtype = np.dtype(obj["dtype"])
            if dtype.hasobject:
                raise ProtocolError("refusing to decode an object array")
            shape = tuple(int(n) for n in obj["shape"])
            data = buffers[int(obj["buffer"])]
            count = int(np.prod(shape, dtype=np.int64)) if shape else 1
            if count * dtype.itemsize != len(data):
                raise ProtocolError("array descriptor does not match its buffer")
            return np.frombuffer(data, dtype=dtype).reshape(shape)
        if tag == "bytes":
            return bytes(buffers[int(obj["buffer"])])
        if tag is not None:
            raise ProtocolError("unknown tag {!r}".format(tag))
        return {key: _unpack(value, buffers) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_unpack(value, buffers) for value in obj]
    return obj


def encode(obj: Any) -> List[Any]:
    """Encode ``obj`` into the pieces of one frame (prefix+header, then buffers)."""
    buffers: List[Any] = []
    tree = _pack(obj, buffers)
    views = [b if isinstance(b, bytes) else memoryview(b) for b in buffers]
    lengths = [len(v) for v in views]
    header = json.dumps({"tree": tree, "buffers": lengths}, separators=(",", ":")).encode("utf-8")
    prefix = _PREFIX.pack(MAGIC, len(header), sum(lengths))
    return [prefix + header] + views


def decode(header: bytes, body: Any) -> Any:
    """Inverse of :func:`encode`; ``body`` is a writable buffer holding all arrays."""
    try:
        meta = json.loads(header.decode("utf-8"))
        lengths = [int(n) for n in meta["buffers"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise ProtocolError("malformed header: {}".format(exc)) from None
    view = memoryview(body)
    if sum(lengths) != len(view):
        raise ProtocolError("buffer lengths do not add up to the body length")
    buffers = []
    offset = 0
    for length in lengths:
        buffers.append(view[offset : offset + length])
        offset += length
    return _unpack(meta["tree"], buffers)


def send(sock: socket.socket, obj: Any) -> None:
    for piece in encode(obj):
        sock.sendall(piece)


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    data = bytearray(n)
    view = memoryview(data)
    got = 0
    while got < n:
        read = sock.recv_into(view[got:], n - got)
        if read == 0:
            raise ConnectionClosed("the peer closed the connection")
        got += read
    return data


def recv(sock: socket.socket) -> Any:
    prefix = _recv_exact(sock, _PREFIX.size)
    magic, header_len, body_len = _PREFIX.unpack(bytes(prefix))
    if magic != MAGIC:
        raise ProtocolError("not a SurgKit frame (bad magic {!r})".format(magic))
    if header_len + body_len > MAX_FRAME_BYTES:
        raise ProtocolError("frame of {} bytes exceeds the limit".format(header_len + body_len))
    header = _recv_exact(sock, header_len)
    body = _recv_exact(sock, body_len)
    return decode(bytes(header), body)


def sanitize(obj: Any, _depth: int = 0) -> Any:
    """Make an arbitrary ``info`` structure sendable.

    Simulators put anything into ``info``: tensors, enums, objects.  Arrays and
    plain values are kept, array-likes with ``numpy()``/``cpu()`` are converted,
    non-string keys are stringified, and whatever remains is replaced by its
    ``repr`` so that nothing silently disappears.
    """
    if _depth > 16:
        return repr(obj)[:200]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject or obj.dtype.kind == "V":
            return repr(obj)[:200]
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize(v, _depth + 1) for k, v in obj.items() if str(k) != _TAG}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [sanitize(v, _depth + 1) for v in obj]
    array = tensor_to_numpy(obj)
    if array is not None:
        return sanitize(array, _depth + 1)
    return repr(obj)[:200]


def tensor_to_numpy(obj: Any) -> Any:
    """Convert a torch-like tensor to NumPy without importing torch; else ``None``."""
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        try:
            return obj.detach().cpu().numpy()
        except Exception:
            return None
    return None


def parse_address(address: str) -> Tuple[str, int]:
    """``"host:port"`` or ``"tcp://host:port"`` -> ``(host, port)``."""
    text = address.strip()
    if "://" in text:
        scheme, text = text.split("://", 1)
        if scheme != "tcp":
            raise ValueError("only tcp:// addresses are supported, got {!r}".format(address))
    host, sep, port = text.rpartition(":")
    if not sep or not host:
        raise ValueError("an address has the form host:port, got {!r}".format(address))
    return host, int(port)
