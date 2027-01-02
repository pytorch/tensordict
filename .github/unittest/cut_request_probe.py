"""Temporary: how often does a wait for an interrupted request not end? Not to be merged."""

import os
import signal
import socket
import sys
import time

from tensordict import NonTensorData, TensorDict

# the name tensordict.tensorclass is the decorator
tensorclass = sys.modules["tensordict.tensorclass"]


class Interrupted:
    """Raises once in recv(), before or after the answer is read."""

    def __init__(self, connection, after):
        self.connection, self.after = connection, after

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def recv(self):
        if self.after:
            self.connection.recv()
        raise KeyboardInterrupt


def old(connection):
    with socket.socket(fileno=os.dup(connection.fileno())) as sender:
        sender.settimeout(None)
        sender.shutdown(socket.SHUT_WR)
        while sender.recv(1 << 16):
            pass
    connection.close()


def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def alarm(*args):
    raise TimeoutError("no end")


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, alarm)
    new = tensorclass._finish_cut_request
    td = TensorDict(a=NonTensorData({"k": 1}), b=NonTensorData({"k": 2}))
    td.share_memory_()
    local = td.get("a")._non_tensordict["data"]._tls.__dict__
    say(f"{sys.version} {sys.platform}")
    for after in (False, True):
        for name, finish in (("old", old), ("new", new), ("old", old), ("new", new)):
            tensorclass._finish_cut_request = finish
            hangs, wrong, slow, longest = 0, 0, 0, 0.0
            for _ in range(2000):
                td["a"]
                local["connection"] = Interrupted(local["connection"], after)
                try:
                    td["a"]
                except KeyboardInterrupt:
                    pass
                local["cut"] = local["cut"].connection
                start = time.monotonic()
                signal.alarm(5)
                try:
                    wrong += td["b"] != {"k": 2}
                except TimeoutError:
                    hangs += 1
                    local.pop("cut").close()
                signal.alarm(0)
                took = time.monotonic() - start
                slow += took > 0.5
                longest = max(longest, took)
                if hangs == 20:
                    break
            say(
                f"{name}, interrupted {'after' if after else 'before'} the answer was"
                f" read: {hangs} without an end, {wrong} wrong, {slow} slower than"
                f" 0.5 s, longest {longest:.2f} s",
            )
