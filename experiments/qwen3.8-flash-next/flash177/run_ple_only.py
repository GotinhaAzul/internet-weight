"""Experimental persistent llama-server: core local, only PLE lookups remote."""
import argparse
from collections import OrderedDict
import ctypes as C
import hashlib
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time

from layout import parse
from ple_rows import MAX_ROWS, PLEClient, install_rows, pinned_table
from run_flash import memfd
from run_sparse_qwen import emit, receive

MODEL = 'Qwen3.8-Flash-Next-GSQ-RCO-'
CORES = {
    'Q2_0': (37623740192, '69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720'),
    'IQ3_S': (54817524224, '4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3'),
}


def check_core(path, quant, verify):
    size, digest = CORES[quant]
    if path.stat().st_size != size:
        raise ValueError(f'Expected pinned {quant} core shard of {size} bytes.')
    with path.open('rb') as f:
        meta, _, _ = parse(f.read(16 * 1024**2))
        if meta.get('general.architecture') != 'qwen4exp' or meta.get('split.no') != 0 or meta.get('split.count') != 2:
            raise ValueError('Wrong core GGUF architecture or split.')
        if verify:
            f.seek(0)
            h = hashlib.sha256()
            while chunk := f.read(4 * 1024**2):
                h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError('Wrong pinned core GGUF checksum.')


class PLEPageWindow:
    """Keep the current batch intact; reclaim other whole pages under pressure."""

    def __init__(self, fd, table, limit):
        self.fd, self.table, self.limit = fd, table, limit
        self.page = os.sysconf('SC_PAGE_SIZE')
        self.permanent = set(range((table.start + self.page - 1) // self.page))
        self.pages = OrderedDict((p, set()) for p in self.permanent)
        self.seen = set()
        self.evicted = 0
        self.punch = C.CDLL(None, use_errno=True).fallocate
        self.punch.argtypes = (C.c_int, C.c_int, C.c_int64, C.c_int64)
        self.punch.restype = C.c_int

    def row_pages(self, idx):
        offset = self.table.start + idx * self.table.stride
        return range(offset // self.page, (offset + self.table.stride - 1) // self.page + 1)

    def evict_page(self, page):
        if self.punch(self.fd, 3, page * self.page, self.page):  # KEEP_SIZE | PUNCH_HOLE
            code = C.get_errno()
            raise OSError(code, os.strerror(code))
        for idx in self.pages.pop(page):
            self.seen.remove(idx)
            for neighbor in self.row_pages(idx):
                if neighbor != page:
                    self.pages[neighbor].remove(idx)
        self.evicted += 1

    def install(self, ids, client):
        wanted = self.permanent.copy()
        unique = set(ids)
        for idx in unique:
            wanted.update(self.row_pages(idx))
        limit_pages = self.limit // self.page
        if len(wanted) > limit_pages:
            raise MemoryError('This PLE batch alone exceeds the backing-page cap.')
        excess = len(self.pages) + sum(page not in self.pages for page in wanted) - limit_pages
        if excess > 0:
            victims = []
            for page in self.pages:
                if page not in wanted:
                    victims.append(page)
                    if len(victims) == excess:
                        break
            if len(victims) != excess:
                raise RuntimeError('Not enough unpinned backing pages.')
            for page in victims:
                self.evict_page(page)
        new = unique - self.seen
        count = install_rows(self.fd, self.table, self.seen, ids, client)
        for idx in new:
            for page in self.row_pages(idx):
                self.pages.setdefault(page, set()).add(idx)
        for page in sorted(wanted - self.permanent):
            self.pages.move_to_end(page)
        return count


def supply(control, fd, table, client, max_allocated, *, evict=False):
    seen = set()
    window = PLEPageWindow(fd, table, max_allocated) if evict else None
    while (header := receive(control, 4)) is not None:
        n, = struct.unpack('<I', header)
        if not 1 <= n <= MAX_ROWS:
            raise ValueError('Bad PLE control count')
        record = receive(control, n * 4)
        if record is None:
            raise EOFError('Truncated PLE control record')
        ids = struct.unpack(f'<{n}I', record)
        if max(ids) >= table.rows:
            raise ValueError('Bad PLE row index')
        t = time.monotonic()
        count = window.install(ids, client) if window else install_rows(fd, table, seen, ids, client)
        allocated = os.fstat(fd).st_blocks * 512
        if allocated > max_allocated:
            raise MemoryError(f'PLE backing pages reached the {max_allocated}-byte cap; restart the server to clear them.')
        # Flush the receipt before releasing this batch to the inference graph.
        emit('ple_batch', supplied_at_ns=time.monotonic_ns(), requested=n, rows=count, data_bytes=count * table.stride,
             allocated_bytes=allocated, evicted_pages_total=window.evicted if window else 0,
             supply_ms=round((time.monotonic()-t)*1000, 3))
        control.sendall(b'Y')



def server_command(backend, model, a, alias):
    """Share exactly the same inference switches with the local parity control."""
    ubatch = a.prefill_ubatch
    return [str(backend), '-m', str(model), '--alias', alias,
            '--host', '127.0.0.1', '--port', str(a.port), '-c', str(a.context),
            '-np', '1', '-ngl', a.gpu_layers, '--n-cpu-moe', str(a.cpu_moe_layers), '-t', str(a.threads),
            '-b', str(max(64, ubatch)), '-ub', str(ubatch), '--lazy-mode', 'on', '--fit', 'off',
            '--no-repack', '--no-warmup', '--cache-ram', '0', '--load-mode', 'mmap']


def run(a):
    backend, hook, core = (p.resolve(strict=True) for p in (a.backend, a.hook, a.core))
    check_core(core, a.quant, a.verify_core)
    if len(Path('/proc/swaps').read_text().splitlines()) != 1:
        raise RuntimeError('Active swap risks writing PLE rows to disk.')
    # Fail before serving if this build cannot interpose the prefetch symbol.
    library = C.CDLL(str(backend.parent / 'libllama.so'))
    getattr(library, '_Z19llama_prefetch_rowsPK11ggml_tensorPKim')
    table = pinned_table()
    with PLEClient(a.ple_row_url, table, os.environ.get('IW_PLE_TOKEN')) as client:
        header = client.header()
        fd = memfd('iw-ple-only', table.size)
        try:
            if os.pwrite(fd, header, 0) != table.start:
                raise IOError('Short PLE header write.')
            with tempfile.TemporaryDirectory(prefix='ple-only-', dir=a.work_dir) as tmp:
                base = Path(tmp)
                model = base / f'{MODEL}{a.quant}-00001-of-00002.gguf'
                second = base / f'{MODEL}{a.quant}-00002-of-00002.gguf'
                model.symlink_to(core)
                second.symlink_to(f'/proc/self/fd/{fd}')
                parent, child = socket.socketpair()
                with parent, child:
                    env = dict(os.environ, IW_PLE_MODEL_FD=str(fd),
                               IW_PLE_CONTROL_FD=str(child.fileno()), LD_PRELOAD=str(hook),
                               LD_LIBRARY_PATH=str(backend.parent) + (':' + os.environ['LD_LIBRARY_PATH']
                                                if os.environ.get('LD_LIBRARY_PATH') else ''))
                    for key in ('IW_PLE_TOKEN', 'IW_SPARSE_MODEL_FD', 'IW_SPARSE_CONTROL_FD', 'IW_PLE_PAGE_WINDOW'):
                        env.pop(key, None)
                    if a.ple_evict:
                        env['IW_PLE_PAGE_WINDOW'] = '1'
                    cmd = server_command(backend, model, a, f'qwen3.8-fn-{a.quant.lower()}-ple')
                    with subprocess.Popen(cmd, env=env, pass_fds=(fd, child.fileno())) as proc:
                        child.close()
                        try:
                            supply(parent, fd, table, client, a.ple_cache_mib * 1024**2, evict=a.ple_evict)
                            code = proc.wait(timeout=15)
                            if code:
                                raise RuntimeError(f'llama-server exited with code {code}.')
                        finally:
                            if proc.poll() is None:
                                proc.terminate()
                                try:
                                    proc.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    proc.kill()
                                    proc.wait()
                            emit('ple_http', **client.stats)
        finally:
            os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', required=True, type=Path, help='Pinned llama-server b13046, with shared libs')
    p.add_argument('--hook', required=True, type=Path, help='Compiled flash177 qwen_expert_pager.so')
    p.add_argument('--core', required=True, type=Path, help='Local first shard ONLY')
    p.add_argument('--quant', choices=CORES, required=True)
    p.add_argument('--ple-row-url', required=True)
    p.add_argument('--work-dir', type=Path, required=True, help='Existing scratch directory for symlinks (no PLE weights)')
    p.add_argument('--verify-core', action='store_true', help='Check full SHA-256 before starting')
    p.add_argument('--context', type=int, default=2048)
    p.add_argument('--gpu-layers', default='0', help='Layer count, or all')
    p.add_argument('--cpu-moe-layers', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--prefill-ubatch', type=int, choices=(32,64,128,256), default=32,
                   help='Experimental prefill microbatch; defaults to 32 tokens')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--ple-cache-mib', type=int, default=192)
    p.add_argument('--ple-evict', action='store_true',
                   help='Experimental: reuse capped backing pages on the CPU path')
    a = p.parse_args()
    if a.ple_evict and a.gpu_layers != '0':
        p.error('--ple-evict is only validated with CPU gathers; use --gpu-layers 0.')
    if not (256 <= a.context <= 8192 and (a.gpu_layers=='all' or a.gpu_layers in {str(n) for n in range(49)})
            and 0 <= a.cpu_moe_layers <= 48 and 1 <= a.threads <= 128
            and 1 <= a.port <= 65535 and 8 <= a.ple_cache_mib <= 1024):
        p.error('Invalid context, GPU layers, thread count, port, or cache budget.')
    try:
        run(a)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
