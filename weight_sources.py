"""Read exact checkpoint intervals from a shared disk handle and cache them in RAM."""
import os
from threading import Lock


class DiskRanges:
    def __init__(self, path):
        self.file = open(path, "rb", buffering=0)
        self.size = os.fstat(self.file.fileno()).st_size
        self.lock = Lock()

    def read(self, start, length):
        if start < 0 or length <= 0 or start + length > self.size:
            raise ValueError(f"Invalid disk range: {start}+{length} in {self.size}")
        out = bytearray(length)
        view = memoryview(out)
        got = 0
        if hasattr(os, "preadv"):
            # No shared file cursor or intermediate bytes allocation for parallel readers.
            while got < length:
                step = os.preadv(self.file.fileno(), [view[got:]], start + got)
                if not step:
                    break
                got += step
        else:
            with self.lock:
                self.file.seek(start)
                while got < length:
                    step = self.file.readinto(view[got:])
                    if not step:
                        break
                    got += step
        if got != length:
            raise IOError(f"Short disk read: {start}+{length}, got {got}")
        return out


class RamRanges:
    """Bounded exact-range cache that doesn't evict in a cyclic layer scan.

    Buffers are read-only by convention. Once filled, uncached reads pass
    through without evicting hot pages just before their next use.
    """
    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.resident = self.hit_bytes = self.hits = 0
        self.pages = {}
        self.lock = Lock()

    def get(self, key):
        with self.lock:
            data = self.pages.get(key)
            if data is not None:
                self.hits += 1
                self.hit_bytes += len(data)
            return data

    def put(self, key, data):
        with self.lock:
            if key not in self.pages and self.resident + len(data) <= self.max_bytes:
                self.pages[key] = data
                self.resident += len(data)
