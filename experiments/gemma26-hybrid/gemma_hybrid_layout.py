"""Bounded GGUF metadata/routed-expert index and immutable byte-range cache."""
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

MIB = 1 << 20
# GGML's on-disk block geometry, b13046. Deliberately reject unknown types.
GGML_BLOCKS = {
    0: (1,4), 1: (1,2), 2: (32,18), 3: (32,20), 6: (32,22), 7: (32,24),
    8: (32,34), 9: (32,36), 10: (256,84), 11: (256,110), 12: (256,144),
    13: (256,176), 14: (256,210), 15: (256,292), 16: (256,66),
    17: (256,74), 18: (256,98), 19: (256,50), 20: (32,18), 21: (256,110),
    22: (256,82), 23: (256,136), 24: (1,1), 25: (1,2), 26: (1,4),
    27: (1,8), 28: (1,8), 29: (256,56), 30: (1,2), 34: (256,54),
    35: (256,66), 39: (32,17), 40: (64,36), 41: (128,18), 42: (64,18),
    43: (1,1),
}
META = {0:"B", 1:"b", 2:"H", 3:"h", 4:"I", 5:"i", 6:"f", 7:"?", 10:"Q", 11:"q", 12:"d"}
EXP = re.compile(r"blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.weight\Z")


class _Cursor:
    def __init__(self, read, size):
        self.read = read
        self.limit = min(size, 64*MIB)
        self.step = 2*MIB
        self.pos = 0
        self.data = bytearray()

    def take(self, n):
        end = self.pos+n
        if n<0 or end>self.limit:
            raise ValueError("GGUF metadata exceeds safety limit")
        while end > len(self.data):
            start=len(self.data)
            want=min(self.step,self.limit-start)
            raw=self.read(start,want)
            if len(raw)!=want:
                raise ValueError("Truncated GGUF metadata")
            self.data.extend(raw)
        v=bytes(self.data[self.pos:end])
        self.pos=end
        return v

    def skip(self,n):
        if n<0 or n+self.pos>self.limit:
            raise ValueError("GGUF metadata exceeds safety limit")
        self.pos+=n

    def unpack(self,f):
        return struct.unpack("<"+f,self.take(struct.calcsize("<"+f)))

    def scalar(self,f):
        return self.unpack(f)[0]

    def string(self, load=True):
        size=self.scalar("Q")
        if load:
            if size>64*1024:
                raise ValueError("Oversized GGUF metadata name/value")
            return self.take(size).decode("utf-8")
        self.skip(size)

    def value(self,kind,keep=False):
        if kind in META:
            if keep:
                return self.scalar(META[kind])
            self.skip(struct.calcsize("<"+META[kind]))
        elif kind==8:
            return self.string(keep)
        elif kind==9:
            sub,n=self.unpack("IQ")
            if keep or n>8_000_000:
                raise ValueError("Invalid GGUF metadata array")
            if sub==8:
                for _ in range(n): self.string(False)
            elif sub in META:
                self.skip(n*struct.calcsize("<"+META[sub]))
            else:
                raise ValueError("Unknown GGUF metadata array type")
        else:
            raise ValueError("Unknown GGUF metadata type")


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple
    kind: int
    offset: int
    length: int

    def expert_span(self, expert):
        if not EXP.fullmatch(self.name) or len(self.dims)!=3 or not 0<=expert<self.dims[2]:
            raise ValueError("Unknown or out-of-range expert")
        n=self.length//self.dims[2]
        return self.offset+expert*n,n


@dataclass(frozen=True)
class Layout:
    size: int
    data_offset: int
    architecture: str
    layers: int
    expert_count: int
    expert_used_count: int
    tensors: tuple
    experts: dict

    @classmethod
    def from_reader(cls, read_at, size, require_gemma=True):
        c=_Cursor(read_at,size)
        if c.take(4)!=b"GGUF" or c.scalar("I") not in (2,3):
            raise ValueError("Expected little-endian GGUF v2/v3")
        nt,nm=c.unpack("QQ")
        if not 0<nt<=100_000 or nm>100_000:
            raise ValueError("GGUF tensor or metadata count exceeds safety limit")
        key_types={
            "general.architecture":8, "general.alignment":4,
            "gemma4.block_count":4, "gemma4.expert_count":4,
            "gemma4.expert_used_count":4, "gemma4.expert_feed_forward_length":4,
            "gemma4.embedding_length":4,
        }
        meta={}
        for _ in range(nm):
            key, kind=c.string(),c.scalar("I")
            if key in key_types:
                if kind!=key_types[key] or key in meta:
                    raise ValueError(f"Invalid or duplicated GGUF metadata: {key}")
                meta[key]=c.value(kind,True)
            else:
                c.value(kind)
        arch=meta.get("general.architecture","")
        align=meta.get("general.alignment",32)
        if align>4096 or align<8 or align&(align-1):
            raise ValueError("Invalid GGUF tensor alignment")
        names=set()
        raw=[]
        for _ in range(nt):
            name,nd=c.string(),c.scalar("I")
            if name in names or not 1<=nd<=4:
                raise ValueError(f"Invalid or duplicate GGUF tensor: {name}")
            names.add(name)
            dims=c.unpack("Q"*nd)
            typ,offset=c.unpack("IQ")
            if not all(dims) or typ not in GGML_BLOCKS or offset%align:
                raise ValueError(f"Unsupported GGUF tensor geometry: {name}")
            bs,bytes_=GGML_BLOCKS[typ]
            if dims[0]%bs:
                raise ValueError(f"Tensor rows are not multiples of block size: {name}")
            length=dims[0]//bs*bytes_*math.prod(dims[1:])
            raw.append((name,dims,typ,offset,length))
        data=(c.pos+align-1)//align*align
        # Ensure the complete alignment padding is actually available.
        c.take(data-c.pos)
        tensors=tuple(Tensor(name,dims,typ,data+off,n) for name,dims,typ,off,n in
                      sorted(raw,key=lambda t:t[3]))
        end=data
        for tensor in tensors:
            if tensor.offset<end or tensor.offset+tensor.length>size:
                raise ValueError(f"Overlapping/out-of-bounds tensor {tensor.name}")
            end=tensor.offset+tensor.length
        experts={}
        for t in tensors:
            m=EXP.fullmatch(t.name)
            if m:
                if len(t.dims)!=3:
                    raise ValueError(f"Unsupported expert tensor rank: {t.name}")
                key=int(m[1]),m[2]
                if key in experts or m[1]!=str(key[0]):
                    raise ValueError(f"Invalid or duplicate expert tensor: {t.name}")
                experts[key]=t
        nl=meta.get("gemma4.block_count",0)
        ne=meta.get("gemma4.expert_count",0)
        k=meta.get("gemma4.expert_used_count",0)
        nf=meta.get("gemma4.expert_feed_forward_length",0)
        em=meta.get("gemma4.embedding_length",0)
        if require_gemma:
            if arch!="gemma4" or not 1<=nl<=128 or not 1<=k<=ne<=512 or not nf or not em or not experts:
                raise ValueError("Expected Gemma 4 MoE metadata")
            layers={i for i,_ in experts}
            router_layers={i for i in range(nl) if f"blk.{i}.ffn_gate_inp.weight" in names}
            if layers!=router_layers or any(i>=nl for i in layers):
                raise ValueError("Missing or unexpected Gemma 4 routed layers")
            for i in layers:
                kinds={kind for layer,kind in experts if layer==i}
                if kinds not in ({"gate_up","down"},{"gate","up","down"}):
                    raise ValueError(f"Incomplete/mixed expert tensors in layer {i}")
                shapes={"gate_up":(em,2*nf,ne),"gate":(em,nf,ne),"up":(em,nf,ne),"down":(nf,em,ne)}
                for kind in kinds:
                    t=experts[i,kind]
                    if t.dims!=shapes[kind] or t.kind!=2:
                        raise ValueError(f"Expected Q4_0 expert geometry in {t.name}, got {t.dims} type {t.kind}")
        return cls(size,data,arch,nl,ne,k,tensors,experts)

    def startup_spans(self):
        """Every byte outside expert matrices, including metadata/alignment."""
        pos=0
        for tensor in sorted(self.experts.values(),key=lambda t:t.offset):
            if tensor.offset>pos:
                yield pos,tensor.offset-pos
            pos=tensor.offset+tensor.length
        if pos<self.size:
            yield pos,self.size-pos


class Origin:
    """Exact HTTPS ranges from an immutable pin; optional loopback for tests."""
    def __init__(self, asset, timeout=30, allow_loopback=False):
        self.asset=asset
        self.timeout=timeout
        self.allow_loopback=allow_loopback
        self.lock=threading.Lock()
        self.requests=0
        self.bytes=0
        self._safe(asset.url)
        check_redirect = self._safe

        class Redirect(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                check_redirect(newurl)
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        self.opener = build_opener(Redirect())

    def _safe(self, url):
        p=urlsplit(url)
        if (p.username is not None or not p.hostname
            or p.scheme!="https" and not(self.allow_loopback and p.scheme=="http" and
                p.hostname in ("127.0.0.1","localhost","::1"))):
            raise ValueError("Weight origin must be HTTPS (or explicit loopback test)")

    def read(self,offset,length):
        if offset<0 or length<1 or offset+length>self.asset.size:
            raise ValueError("Requested range is outside the model")
        p=urlsplit(self.asset.url)
        end=offset+length-1
        query=parse_qsl(p.query,keep_blank_values=True)+[("iw_range",f"{offset}-{end}")]
        url=urlunsplit(p._replace(query=urlencode(query)))
        req=Request(url,headers={"Range":f"bytes={offset}-{end}","Accept-Encoding":"identity"})
        for attempt in range(3):
            try:
                with self.opener.open(req,timeout=self.timeout) as res:
                    self._safe(res.geturl())
                    if (res.status!=206 or res.headers.get("Content-Range")!=f"bytes {offset}-{end}/{self.asset.size}"
                        or res.headers.get("Content-Encoding","identity")!="identity"):
                        raise ValueError("Origin did not return the pinned exact range")
                    raw=res.read(length+1)
                    if len(raw)!=length:
                        raise ValueError("Origin returned a truncated or oversized range")
                break
            except HTTPError as e:
                if attempt==2 or e.code not in (408,429,500,502,503,504):
                    raise
            except (URLError,TimeoutError,IncompleteRead):
                if attempt==2:
                    raise
            time.sleep(attempt+1)
        with self.lock:
            self.requests+=1
            self.bytes+=len(raw)
        return raw


class RangeStore:
    """Exact span cache; callers choose a stable chunk plan.

    A SHA in the filename detects accidental disk corruption. For cryptographic
    verification against a trusted independent manifest, pass all expected
    hashes as {(offset,length): sha256}. Without that manifest, trust the pinned
    HTTPS origin for the first copy; the published whole-file hash is only the
    cache namespace, not an independent proof for each response.
    """
    def __init__(self, origin, directory=None, *, disk_budget=0, ram_budget=0,
                 max_chunk=4*MIB, trusted_hashes=None):
        import fcntl
        if min(disk_budget,ram_budget)<0 or not 0<max_chunk<=64*MIB:
            raise ValueError("Invalid cache budget or chunk cap")
        if disk_budget and directory is None:
            raise ValueError("A disk budget requires a cache directory")
        self.origin=origin
        self.disk_budget=disk_budget
        self.ram_budget=ram_budget
        self.max_chunk=max_chunk
        self.trusted=trusted_hashes
        self.disk=OrderedDict()
        self.ram=OrderedDict()
        self.inflight={}
        self.trace=None
        self.cache_only=False
        self.lock=threading.Lock()
        self.stats=dict(disk_hits=0,ram_hits=0,origin_reads=0,origin_bytes=0,corrupt_blocks=0,
                        disk_evictions=0,joined_reads=0,disk_bytes=0,ram_bytes=0)
        self.root=None
        self.file_lock=None
        if disk_budget:
            asset=origin.asset
            ns=hashlib.sha256(json.dumps([1,asset.url,asset.size,asset.sha],separators=(",",":")).encode()).hexdigest()
            self.root=Path(directory)/ns
            self.root.mkdir(parents=True,exist_ok=True)
            self.file_lock=(self.root/"lock").open("ab")
            try:
                fcntl.flock(self.file_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                entries=[]
                for path in self.root.iterdir():
                    if path.is_symlink():
                        continue
                    if path.name.startswith(".pending-"):
                        path.unlink(missing_ok=True)
                        continue
                    m=re.fullmatch(r"(\d+)-(\d+)-([a-f0-9]{64})\.bin",path.name)
                    if not m or not path.is_file():
                        continue
                    start,n=int(m[1]),int(m[2])
                    st=path.stat()
                    if not n or start+n>asset.size or n!=st.st_size:
                        self.stats["corrupt_blocks"]+=1
                        path.unlink(missing_ok=True)
                        continue
                    entries.append((st.st_mtime_ns,(start,n),path,m[3]))
                for _,key,path,digest in sorted(entries):
                    if key in self.disk:
                        self._remove_disk(key)
                    self.stats["disk_bytes"]+=key[1]
                    self.disk[key]=path,digest
                self._evict_disk(0)
            except BaseException:
                self.close()
                raise

    def close(self):
        if self.file_lock is not None:
            self.file_lock.close()
            self.file_lock=None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def _expected(self,key):
        if self.trusted is None:
            return None
        try:
            value=self.trusted[key]
        except KeyError as e:
            raise ValueError(f"Trusted manifest lacks range {key}") from e
        if not isinstance(value,str) or not re.fullmatch(r"[a-f0-9]{64}",value):
            raise ValueError("Invalid trusted manifest SHA-256")
        return value

    def _remove_disk(self,key):
        path,digest=self.disk.pop(key)
        path.unlink(missing_ok=True)
        self.stats["disk_bytes"]-=key[1]

    def _evict_disk(self,reserve):
        while self.stats["disk_bytes"]+reserve>self.disk_budget and self.disk:
            self._remove_disk(next(iter(self.disk)))
            self.stats["disk_evictions"]+=1

    def _save_disk(self,key,raw,digest):
        from tempfile import NamedTemporaryFile
        if self.root is None or key[1]>self.disk_budget:
            return
        self._evict_disk(key[1])
        with NamedTemporaryFile(dir=self.root,prefix=".pending-",delete=False) as out:
            tmp=Path(out.name)
            try:
                out.write(raw)
                out.close()
                path=self.root/f"{key[0]}-{key[1]}-{digest}.bin"
                os.replace(tmp,path)
                self.disk[key]=path,digest
                self.stats["disk_bytes"]+=key[1]
            finally:
                tmp.unlink(missing_ok=True)

    def _save_ram(self,key,raw):
        if key[1]>self.ram_budget:
            return
        while self.stats["ram_bytes"]+key[1]>self.ram_budget:
            old,_=self.ram.popitem(last=False)
            self.stats["ram_bytes"]-=old[1]
            if self.trace is not None:
                self.trace('evict',offset=old[0],length=old[1],ram_bytes=self.stats["ram_bytes"])
        self.ram[key]=raw
        self.stats["ram_bytes"]+=key[1]

    def _traced_result(self, key, source, start, raw):
        if self.trace is not None:
            self.trace('read',offset=key[0],length=key[1],source=source,
                       elapsed_ns=time.monotonic_ns()-start)
        return raw

    def read(self, offset, length):
        if offset<0 or not 0<length<=self.max_chunk or offset+length>self.origin.asset.size:
            raise ValueError("Invalid or oversized cache span")
        key=(offset,length)
        expected=self._expected(key)
        started=time.monotonic_ns() if self.trace is not None else 0
        with self.lock:
            if key in self.ram:
                self.ram.move_to_end(key)
                self.stats["ram_hits"]+=1
                return self._traced_result(key,"ram",started,self.ram[key])
            if key in self.disk:
                path,digest=self.disk[key]
                try:
                    with path.open("rb") as f:
                        raw=f.read(length+1)
                    good=len(raw)==length and hashlib.sha256(raw).hexdigest()==digest and (
                        expected is None or digest==expected)
                except OSError:
                    good=False
                if good:
                    self.disk.move_to_end(key)
                    os.utime(path,None)
                    self.stats["disk_hits"]+=1
                    self._save_ram(key,raw)
                    return self._traced_result(key,"ssd",started,raw)
                self.stats["corrupt_blocks"]+=1
                self._remove_disk(key)
            if self.cache_only:
                raise ValueError(f"Local cache missing or invalid range {key}; refusing to predownload. Check --dir.")
            future=self.inflight.get(key)
            owner=future is None
            if owner:
                future=self.inflight[key]=Future()
            else:
                self.stats["joined_reads"]+=1
        if not owner:
            return self._traced_result(key,"joined",started,future.result())
        try:
            raw=self.origin.read(offset,length)
            if len(raw)!=length:
                raise ValueError("Short range from origin")
            digest=hashlib.sha256(raw).hexdigest()
            if expected is not None and digest!=expected:
                raise ValueError("Origin range SHA-256 does not match trusted manifest")
            with self.lock:
                self.stats["origin_reads"]+=1
                self.stats["origin_bytes"]+=len(raw)
                self._save_disk(key,raw,digest)
                self._save_ram(key,raw)
                future.set_result(raw)
                return self._traced_result(key,"https",started,raw)
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                self.inflight.pop(key)
