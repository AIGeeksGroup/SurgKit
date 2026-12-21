import socket
import threading

import numpy as np
import pytest

from surgkit.remote import protocol


def round_trip(obj):
    pieces = protocol.encode(obj)
    head = bytes(pieces[0])
    magic, header_len, body_len = protocol._PREFIX.unpack(head[: protocol._PREFIX.size])
    assert magic == protocol.MAGIC
    header = head[protocol._PREFIX.size :]
    assert len(header) == header_len
    body = bytearray(b"".join(bytes(p) for p in pieces[1:]))
    assert len(body) == body_len
    return protocol.decode(header, body)


def test_round_trip_nested_structures():
    obj = {
        "images": {"cam": np.arange(24, dtype=np.uint8).reshape(2, 4, 3)},
        "state": {"q": np.linspace(0, 1, 5, dtype=np.float32)},
        "scalars": [1, 2.5, True, None, "text", float("inf")],
        "empty": np.zeros((0, 3), dtype=np.float64),
        "zero_dim": np.float32(3.5),
        "raw": b"\x00\x01\xff",
        "tuple": (1, 2),
    }
    out = round_trip(obj)
    assert np.array_equal(out["images"]["cam"], obj["images"]["cam"])
    assert out["images"]["cam"].dtype == np.uint8
    assert np.array_equal(out["state"]["q"], obj["state"]["q"])
    assert out["scalars"] == [1, 2.5, True, None, "text", float("inf")]
    assert out["empty"].shape == (0, 3)
    assert out["zero_dim"] == 3.5
    assert out["raw"] == b"\x00\x01\xff"
    assert out["tuple"] == [1, 2]  # tuples arrive as lists


def test_non_contiguous_and_big_endian_arrays():
    base = np.arange(20, dtype=np.float64).reshape(4, 5)
    assert np.array_equal(round_trip({"a": base[:, ::2]})["a"], base[:, ::2])
    big = base.astype(">f8")
    out = round_trip({"a": big})["a"]
    assert np.array_equal(out, base) and out.dtype == np.dtype(">f8")


def test_decoded_arrays_are_writable():
    out = round_trip({"a": np.zeros(3, np.float32)})["a"]
    out[0] = 1.0  # simulators modify actions in place
    assert out[0] == 1.0


@pytest.mark.parametrize(
    "bad",
    [{"a": object()}, {1: "x"}, {"__surgkit__": 1}, {"a": np.array([object()], dtype=object)}],
)
def test_unsendable_objects_are_refused(bad):
    with pytest.raises(protocol.ProtocolError):
        protocol.encode(bad)


def test_decode_refuses_malformed_frames():
    with pytest.raises(protocol.ProtocolError):
        protocol.decode(b"not json", bytearray())
    header = b'{"tree":{"__surgkit__":"ndarray","dtype":"<f4","shape":[4],"buffer":0},"buffers":[8]}'
    with pytest.raises(protocol.ProtocolError, match="does not match"):
        protocol.decode(header, bytearray(8))
    header = b'{"tree":{"__surgkit__":"ndarray","dtype":"|O","shape":[1],"buffer":0},"buffers":[8]}'
    with pytest.raises(protocol.ProtocolError):
        protocol.decode(header, bytearray(8))
    with pytest.raises(protocol.ProtocolError, match="add up"):
        protocol.decode(b'{"tree":null,"buffers":[4]}', bytearray(8))


def test_send_recv_over_a_socket_and_detect_close():
    a, b = socket.socketpair()
    payload = {"x": np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)}
    thread = threading.Thread(target=protocol.send, args=(a, payload))
    thread.start()
    received = protocol.recv(b)
    thread.join()
    assert np.array_equal(received["x"], payload["x"])
    a.close()
    with pytest.raises(protocol.ConnectionClosed):
        protocol.recv(b)
    b.close()


def test_recv_rejects_foreign_data():
    a, b = socket.socketpair()
    a.sendall(b"GET / HTTP/1.1\r\n\r\n" + b"\x00" * 16)
    with pytest.raises(protocol.ProtocolError, match="magic"):
        protocol.recv(b)
    a.close()
    b.close()


def test_sanitize_makes_info_sendable():
    class Tensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array([1.0, 2.0])

    info = {
        "ok": True,
        3: "int key",
        "tensor": Tensor(),
        "object": object(),
        "nested": {"s": {1, 2}, "np": np.int64(7)},
        "objarr": np.array([None], dtype=object),
    }
    clean = protocol.sanitize(info)
    protocol.encode(clean)  # must not raise
    assert clean["3"] == "int key"
    assert np.array_equal(clean["tensor"], [1.0, 2.0])
    assert isinstance(clean["object"], str)
    assert clean["nested"]["np"] == 7 and sorted(clean["nested"]["s"]) == [1, 2]


def test_parse_address():
    assert protocol.parse_address("127.0.0.1:5555") == ("127.0.0.1", 5555)
    assert protocol.parse_address("tcp://node-3:80") == ("node-3", 80)
    for bad in ("localhost", "http://x:1", ":80"):
        with pytest.raises(ValueError):
            protocol.parse_address(bad)
