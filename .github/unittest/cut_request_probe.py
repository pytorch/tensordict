"""Temporary: does a wait for a request that was cut in the middle end? Not to be merged."""

import multiprocessing as mp
import os
import signal
import socket
import struct
import sys
import time

from tensordict import NonTensorData, TensorDict


def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def alarm(*args):
    raise TimeoutError("no end")


def second_shutdown():
    ours, theirs = socket.socketpair()
    ours.shutdown(socket.SHUT_WR)
    try:
        ours.shutdown(socket.SHUT_WR)
    except OSError as err:
        return repr(err)
    return "returns"


class Interrupted:
    """Raises once in recv(), before the answer is read."""

    def __init__(self, connection):
        self.connection = connection

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def recv(self):
        raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, alarm)
    td = TensorDict(a=NonTensorData({"k": 1}), b=NonTensorData({"k": 2}))
    td.share_memory_()
    local = td.get("a")._non_tensordict["data"]._tls.__dict__
    say(f"PROBE {sys.version} {sys.platform}, a second shutdown {second_shutdown()}")
    big = struct.pack("!i", 1 << 20) + b"x" * (1 << 19)
    small = struct.pack("!i", 100) + b"x" * 50
    cuts = {"nothing": b"", "2 bytes": small[:2], "the size": small[:4], "half": small}
    cuts["half of 1 MB"] = big
    for name in ("whole", *cuts):
        hangs, wrong, longest = 0, 0, 0.0
        for _ in range(1500):
            td["a"]
            if name == "whole":
                local["connection"] = Interrupted(local["connection"])
                try:
                    td["a"]
                except KeyboardInterrupt:
                    pass
                local["cut"] = local["cut"].connection
            else:
                local["cut"] = local.pop("connection")
                data = memoryview(cuts[name])
                while data:
                    data = data[os.write(local["cut"].fileno(), data) :]
            start = time.monotonic()
            signal.alarm(5)
            try:
                wrong += td["b"] != {"k": 2}
            except TimeoutError:
                hangs += 1
                cut = local.pop("cut")
                say(f"PROBE HANG, sent {name}: readable {mp.connection.wait([cut], 0)}")
                cut.close()
            signal.alarm(0)
            longest = max(longest, time.monotonic() - start)
            if hangs == 10:
                break
        say(f"PROBE sent {name}: {hangs} hangs, {wrong} wrong, longest {longest:.2f} s")
