"""Linux sparse staging and exact, route-driven Gemma expert paging."""
import ctypes
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, deque

PACKET = struct.Struct("<cc2xII64s")
CHUNK = 4 * 1024**2
PAGE = os.sysconf("SC_PAGE_SIZE")
PUNCH_HOLE_KEEP_SIZE = 0x03
_FALLOCATE = ctypes.CDLL(None, use_errno=True).fallocate
_FALLOCATE.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
_FALLOCATE.restype = ctypes.c_int

def punch(fd, start, length):
    if length and _FALLOCATE(fd, PUNCH_HOLE_KEEP_SIZE, start, length):
        err = ctypes.get_errno()
        raise OSError(err, f"hole punch failed: {os.strerror(err)}")

def pwrite_exact(fd, data, offs):
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, offs)
        if not n:
            raise OSError("short staging write")
        view = view[n:]
        offs += n

def split(start, length, cap=CHUNK):
    while length:
        n = min(length, cap)
        yield start, n
        start += n
        length -= n

def stage_fixed(fd, spans, read, pool):
    # Keep the startup task queue bounded even for smaller chunk sizes.
    pending = deque()
    def put(start, n):
        data = read(start,n)
        if len(data) != n:
            raise IOError("short fixed weight range")
        pwrite_exact(fd,data,start)
    for start, length in spans:
        for offset,n in split(start,length,16*1024**2):
            pending.append(pool.submit(put,offset,n))
            if len(pending) >= 12:
                pending.popleft().result()
    for f in pending:
        f.result()

def recv_exact(conn, size):
    data = bytearray()
    while len(data) < size:
        piece = conn.recv(size-len(data))
        if not piece:
            if data:
                raise IOError("truncated native pager message")
            return None
        data.extend(piece)
    return data

def mask_ids(mask):
    return tuple(n*8 + bit for n,v in enumerate(mask) for bit in range(8) if (v>>bit)&1)

def key_for(kind):
    return {b'U': ("gate_up","up"), b'G': ("gate",), b'D': ("down",)}[kind]

class Pager:
    """One graph stream. Async mode prepares exact down-proj weights while up/gate runs.

    All requests are for the router's actual choice, never a guess. No page is
    punched until ggml has synchronized the operation that was using it.
    """
    def __init__(self, fd, experts, read, mode, batch=1, trace=None):
        if mode not in ("sync","overlap"):
            raise ValueError("unknown pager mode")
        self.fd,self.experts,self.read,self.mode,self.batch=fd,experts,read,mode,batch
        self.current=None
        self.trace=trace
        self.stats=Counter()
        self._stats_lock=threading.Lock()
        self.futures={}
        self.done=set()
        self.inflight=None

    def tensor(self, layer, kind):
        for k in key_for(kind):
            if (layer,k) in self.experts:
                return self.experts[(layer,k)]
        raise ValueError(f"unmapped streamed tensor: {layer} {kind!r}")

    def put(self, start, length):
        data=self.read(start,length)
        if len(data)!=length:
            raise IOError("short streamed expert")
        pwrite_exact(self.fd,data,start)
        with self._stats_lock:
            self.stats['expert_staged_bytes']+=length

    def ranges(self, kind, coalesce=False):
        layer,_,ids=self.current
        t=self.tensor(layer,kind)
        spans=sorted(t.expert_span(i) for i in ids)
        if not coalesce:
            return spans
        # Merge adjacent spans for hole-punching only; exact cache keys stay stable.
        merged=[]
        for off,n in spans:
            if merged and merged[-1][0]+merged[-1][1]==off:
                older,previous=merged[-1]
                merged[-1]=(older,previous+n)
            else:
                merged.append((off,n))
        return merged

    def schedule(self,kind):
        if kind not in self.futures:
            pool = self.down if self.mode=="overlap" and kind==b'D' else self.up
            if self.trace is not None:
                layer,_,ids=self.current
                tensor=self.tensor(layer,kind)
                self.trace('ranges',route=self.stats['route_events'],layer=layer,kind=kind.decode(),
                           experts=[[i,list(split(*tensor.expert_span(i)))] for i in ids])
            self.futures[kind]=[pool.submit(self.put,off,n)
                                for start,length in self.ranges(kind)
                                for off,n in split(start,length)]
        return self.futures[kind]

    def drop(self,kind):
        for start,length in self.ranges(kind,coalesce=True):
            # Only punch interior pages of the selected span. A boundary page
            # may contain fixed tensor data or another expert not retired yet.
            begin=(start+PAGE-1)//PAGE*PAGE
            end=(start+length)//PAGE*PAGE
            if end > begin:
                punch(self.fd,begin,end-begin)
                self.stats['punched_bytes']+=end-begin

    def serve(self,conn):
        with ThreadPoolExecutor(max_workers=3) as self.up, ThreadPoolExecutor(max_workers=2) as self.down:
            while packet := recv_exact(conn,PACKET.size):
                op,kind,layer,n,mask=PACKET.unpack(packet)
                ids=mask_ids(mask)
                if packet[2:4] != b'\0\0' or not 1 <= n <= self.batch or not ids or len(ids)>8*n:
                    raise ValueError("bad native route packet")
                if op==b'R':
                    if kind!=b'-' or self.current is not None:
                        raise ValueError("router arrived before previous layer finished")
                    self.current=(layer,n,ids)
                    required={b'U',b'D'}
                    if (layer,"gate") in self.experts:
                        required.add(b'G')
                    self.required=required
                    self.stats['route_events']+=1
                    if self.trace is not None:
                        self.trace('route',route=self.stats['route_events'],layer=layer,
                                   batch_tokens=n,experts=ids)
                    if self.mode=="overlap":
                        for k in (b'U',b'G',b'D'):
                            if k in required:
                                self.schedule(k)
                    continue
                if (layer,n,ids)!=self.current or kind not in self.required:
                    raise ValueError("expert operation without matching route")
                if op==b'N':
                    if self.inflight is not None or kind in self.done:
                        raise ValueError("duplicate or unsynchronized expert operation")
                    t=time.perf_counter_ns()
                    futures=self.schedule(kind)
                    self.stats['ready_ops']+=int(all(f.done() for f in futures))
                    for f in futures:
                        f.result()
                    waited=time.perf_counter_ns()-t
                    self.stats['expert_wait_ns']+=waited
                    if self.trace is not None:
                        self.trace('wait',route=self.stats['route_events'],layer=layer,kind=kind.decode(),
                                   elapsed_ns=waited)
                    self.stats['expert_ops']+=1
                    self.inflight=kind
                    conn.sendall(b'Y')
                elif op==b'D':
                    if self.inflight != kind:
                        raise ValueError("expert completion without matching operation")
                    self.drop(kind)
                    self.done.add(kind)
                    self.inflight=None
                    if self.done==self.required:
                        self.current=None
                        self.futures.clear()
                        self.done.clear()
                else:
                    raise ValueError("invalid native pager opcode")
        if self.current is not None:
            raise IOError("inference ended while an expert operation was active")
