"""Stage an immutable, pinned GGUF in anonymous RAM and exec llama.cpp."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sys
import time
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

E4B_Q4_URL = ("https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/"
              "resolve/51db8454ac67b58ed848e54d4111be2ad16ba4bf/gemma-4-E4B-it-Q4_0.gguf")
E4B_Q4_BYTES = 4_590_807_392
E4B_Q4_SHA256 = "a555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2"
E2B_Q4_URL = ("https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/"
              "resolve/2a8538c2e2d4687953a86c422c7c623cfd022880/gemma-4-E2B-it-Q4_0.gguf")
E2B_Q4_BYTES = 2_841_481_184
E2B_Q4_SHA256 = "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52"
MIB = 1024**2


def available_memory():
    limits = []
    try:
        row = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
        limits.append(int(row.split()[1]) * 1024)
    except (OSError, ValueError, StopIteration):
        pass
    try:
        root = Path("/sys/fs/cgroup")
        cap = (root / "memory.max").read_text().strip()
        if cap != "max":
            limits.append(int(cap) - int((root / "memory.current").read_text()))
    except (OSError, ValueError):
        pass
    return min(limits) if limits else None


def fetch(fd, url, size, digest, report):
    """Stream one response, continuing at the exact offset after a short read."""
    request_count = received = 0
    sha = hashlib.sha256()
    for attempt in range(3):
        hdr = {"Accept-Encoding": "identity"}
        if received:
            hdr["Range"] = f"bytes={received}-{size - 1}"
        report(received, request_count)
        try:
            req = Request(url, headers=hdr)
            request_count += 1
            with urlopen(req, timeout=40) as response:
                final_scheme = urlsplit(response.geturl()).scheme
                if final_scheme not in ("http", "https") or (url.startswith("https://") and final_scheme != "https"):
                    raise ValueError("redirecionamento inseguro para os pesos")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("o GGUF não deve chegar comprimido")
                if received:
                    expected = f"bytes {received}-{size - 1}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("origem não retomou no intervalo correto")
                elif response.status != 200:
                    raise ValueError(f"resposta HTTP inesperada: {response.status}")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != size - received:
                    raise ValueError("tamanho HTTP diferente do publicado")
                while received < size:
                    data = response.read1(min(MIB, size - received))
                    if not data:
                        raise EOFError("resposta interrompida")
                    view = memoryview(data)
                    while view:
                        n = os.write(fd, view)
                        if not n:
                            raise ValueError("não foi possível gravar os pesos na RAM")
                        view = view[n:]
                    sha.update(data)
                    received += len(data)
                    report(received, request_count)
                if response.read1(1):
                    raise ValueError("origem enviou mais bytes que o previsto")
            break
        except HTTPError as exc:
            exc.close()
            if attempt == 2 or exc.code not in (408, 429, 500, 502, 503, 504):
                raise
        except (URLError, TimeoutError, EOFError, http.client.IncompleteRead, ConnectionError):
            if attempt == 2 or received == size:
                raise
        time.sleep(1 << attempt)
    if received != size or sha.hexdigest() != digest:
        raise ValueError("SHA-256 dos pesos não confere; inferência abortada")
    return request_count


def fetch_ranges(fd, url, size, digest, report, workers, page_bytes=64*MIB):
    """Write nonoverlapping HTTP Range pages into a memfd; verify whole SHA."""
    os.ftruncate(fd, size)
    gate = Lock()
    count = transferred = 0
    delim = "&" if "?" in url else "?"

    def page(start):
        nonlocal count, transferred
        end = min(start+page_bytes, size)-1
        # Keep intermediaries from serving a cached response for another Range.
        endpoint = f"{url}{delim}iw_range={start}-{end}"
        headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{end}"}
        for attempt in range(4):
            with gate:
                count += 1
            try:
                with urlopen(Request(endpoint, headers=headers), timeout=35) as response:
                    final = urlsplit(response.geturl()).scheme
                    if final not in ("http","https") or (url.startswith("https://") and final!="https"):
                        raise ValueError("redirecionamento inseguro para os pesos")
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("origem respondeu com intervalo incorreto")
                    if response.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("o GGUF não deve chegar comprimido")
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) != end-start+1:
                        raise ValueError("tamanho de intervalo incorreto")
                    pos = start
                    while pos <= end:
                        data = response.read1(min(MIB, end-pos+1))
                        if not data:
                            raise EOFError("intervalo interrompido")
                        view = memoryview(data)
                        while view:
                            n = os.pwrite(fd,view,pos)
                            if not n:
                                raise ValueError("não foi possível gravar os pesos na RAM")
                            pos += n
                            view = view[n:]
                    if response.read1(1):
                        raise ValueError("origem enviou bytes além do intervalo")
                with gate:
                    transferred += end-start+1
                    report(transferred,count)
                return
            except HTTPError as exc:
                exc.close()
                if attempt == 3 or exc.code not in (408,429,500,502,503,504):
                    raise
            except (URLError, TimeoutError, EOFError, http.client.IncompleteRead, ConnectionError):
                if attempt == 3:
                    raise
            time.sleep(1 << attempt)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(page,range(0,size,page_bytes)))
    sha=hashlib.sha256()
    for offset in range(0,size,4*MIB):
        block=os.pread(fd,min(4*MIB,size-offset),offset)
        if not block:
            raise ValueError("memfd truncado durante a verificação")
        sha.update(block)
    if transferred!=size or sha.hexdigest()!=digest:
        raise ValueError("SHA-256 dos pesos não confere; inferência abortada")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=E4B_Q4_URL)
    parser.add_argument("--size", type=int, default=E4B_Q4_BYTES)
    parser.add_argument("--sha256", default=E4B_Q4_SHA256)
    parser.add_argument("--ranges", type=int, default=1, choices=range(1,17),
                        help="parallel exact-range readers; 1 uses the resumable sequential downloader")
    parser.add_argument("--require-no-swap",action="store_true",
                        help="refuse if swap is active (memfd pages can otherwise swap)")
    parser.add_argument("backend", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    backend = args.backend[1:] if args.backend[:1] == ["--"] else args.backend
    if not backend or args.size <= 0 or not re.fullmatch(r"[0-9a-f]{64}", args.sha256):
        parser.error("informe tamanho, SHA-256 e comando do llama.cpp")
    if not hasattr(os, "memfd_create") or not Path("/proc/self/fd").is_dir():
        parser.error("Web → RAM requer Linux com memfd e /proc")
    if urlsplit(args.url).scheme not in ("https", "http"):
        parser.error("origem deve usar HTTP(S)")
    import fcntl

    try:
        if args.require_no_swap and len(Path("/proc/swaps").read_text().splitlines()) != 1:
            raise ValueError("swap está ativo; não posso garantir pesos somente em RAM")
        available = available_memory()
        if available is not None and available < args.size + 512 * MIB:
            raise ValueError(f"RAM livre insuficiente: {available / MIB:.0f} MiB disponíveis; "
                             f"reserve ao menos {args.size / MIB + 512:.0f} MiB")
        fd = os.memfd_create("internet-weight-gguf", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            started = time.monotonic()
            last = started - 1
            print(f"Carregando {args.size / MIB:.0f} MiB pela web para RAM, sem arquivo no SSD.",
                  file=sys.stderr, flush=True)
            def report(done, requests):
                nonlocal last
                now = time.monotonic()
                if now - last >= 0.5:
                    last = now
                    print(json.dumps(dict(iw_event="download", checkpoint_bytes=done,
                                          range_requests=requests, download_total_bytes=args.size,
                                          download_mib_s=done / MIB / max(1e-6, now-started))),
                          file=sys.stderr, flush=True)
            requests = (fetch_ranges(fd,args.url,args.size,args.sha256,report,args.ranges)
                        if args.ranges > 1 else fetch(fd,args.url,args.size,args.sha256,report))
            # Python builds with older libc headers may omit these Linux ABI constants.
            fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), 0x000f)
            os.set_inheritable(fd, True)
            print(json.dumps(dict(iw_event="download_ready", checkpoint_bytes=args.size,
                                  range_requests=requests, download_total_bytes=args.size,
                                  q4_fetch_s=time.monotonic()-started)), file=sys.stderr, flush=True)
            os.execv(backend[0], [backend[0], "-m", f"/proc/self/fd/{fd}", *backend[1:]])
        finally:
            os.close(fd)
    except (OSError, ValueError, EOFError, http.client.HTTPException) as exc:
        print(f"internet-weight: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
