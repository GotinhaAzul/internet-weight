"""Bounded exact expert retention for the cyclic Nano layer walk.

No prefetches; policy changes which already fetched byte ranges are kept, not
the router, its sampling, or what happens on a miss.
"""
from collections import Counter, defaultdict
import ctypes

from run_sparse_qwen import Pager, cl


class LayerRetention:
    def __init__(self, sizes):
        self.sizes = sizes
        self.visits = Counter()
        self.history = {}
        self.clock = 0

    def victims(self, resident, need, bytes_to_free):
        """Observe this route once. Return only currently unused resident keys."""
        layer, _ = next(iter(need))
        self.visits[layer] += 1
        visit = self.visits[layer]
        self.clock += 1
        for key in need:
            freq, seen, _ = self.history.get(key, (0, visit, 0))
            # Count this route, halving former hits on each visit to its layer.
            self.history[key] = (1 + freq * 0.5**(visit-seen), visit, self.clock)
        if bytes_to_free <= 0:
            return []
        footprint = Counter()
        choices = defaultdict(list)
        for key in resident:
            layer = key[0]
            footprint[layer] += self.sizes[layer]
            if key not in need:
                freq, seen, clock = self.history[key]
                choices[layer].append((freq * 0.5**(self.visits[layer]-seen), clock, key))
        for seq in choices.values():
            seq.sort(reverse=True)
        out = []
        while bytes_to_free > 0:
            # Evict first from the most occupied layer, then the lowest recent
            # frequency. Stable recency/ID tie breaks make replay reproducible.
            layer = min((l for l in choices if choices[l]), key=lambda l: (-footprint[l], choices[l][-1]))
            key = choices[layer].pop()[2]
            n = self.sizes[layer]
            footprint[layer] -= n
            bytes_to_free -= n
            out.append(key)
        return out


class NanoPager(Pager):
    def __init__(self, *args, policy="lru", **kwargs):
        super().__init__(*args, **kwargs)
        self.retention = LayerRetention(self.sizes) if policy == "layer-retain" else None
        if policy not in ("lru", "layer-retain"):
            raise ValueError("unknown cache policy")

    def ensure(self, layer, ids):
        if self.retention is not None:
            if layer not in self.tab or not ids or min(ids)<0 or max(ids)>=512:
                raise ValueError("bad IDs")
            need = {(layer, e) for e in ids}
            n = self.sizes[layer]
            if len(need)*n > self.limit:
                raise MemoryError("routed experts for this microbatch exceed the cache limit")
            # Use the shared Pager's existing exact HTTP, hole punches, and
            # active expert guard. Only change the idle eviction order.
            for key in reversed(self.retention.victims(self.cache, need, self.used + n*len(need-self.cache.keys()) - self.limit)):
                self.cache.move_to_end(key, last=False)
        return super().ensure(layer, ids)

    def release(self):
        """Drop all routed bank extents, after the backend exits.

        Per-expert partial punches can leave zero-filled allocation in interior
        pages when two experts share a physical page. Merge adjacent banks for
        reset. Do not punch any part of the fixed-weight spans between banks.
        """
        banks=[]
        for lo, hi in sorted((start,start+512*n) for bank in self.tab.values() for start,n,*_ in bank):
            if banks and banks[-1][1]==lo:
                banks[-1]=(banks[-1][0],hi)
            else:
                banks.append((lo,hi))
        for lo,hi in banks:
            if cl.fallocate(self.fd, 3, lo, hi-lo):
                raise OSError(ctypes.get_errno(), "punch routed banks")
        self.cache.clear()
        self.used = 0
