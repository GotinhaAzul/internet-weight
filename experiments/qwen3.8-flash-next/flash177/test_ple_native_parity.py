"""Use real sampled Qwen rows through HTTP and pinned ggml CPU GET_ROWS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import random
import socket
import struct
import subprocess
import tempfile
import threading

from hf_ranges import ExactRanges
from ple_rows import PIN, PLEClient, make_server, pinned_table
from run_flash import memfd
from run_ple_only import supply

SAMPLES = 28
PASSES = 12
BATCH = 16
AUTHENTIC_FIXTURE_SHA256 = "8c4d0a7bab7d12fb9294c18e295e6c8c085b2f5522e401701fe85c438425c6eb"


def download(table):
    manifest = json.loads(PIN.read_text())
    entry, = (e for e in manifest['siblings'] if e['rfilename'].endswith('00002-of-00002.gguf'))
    url = f"https://huggingface.co/{manifest['id']}/resolve/{manifest['sha']}/{entry['rfilename']}"
    # Deliberately include a row spanning two Linux pages in one pressure batch.
    if os.sysconf('SC_PAGE_SIZE') != 4096:
        raise RuntimeError('Fixture expects 4 KiB pages')
    rng = random.Random(13046)
    ids = rng.sample(range(table.rows), SAMPLES)
    ids[4] = 43
    src = ExactRanges(url, entry['size'])
    try:
        header = src(0, table.start)
        def row(idx):
            offset = table.start + idx * table.stride
            return src(offset, offset + table.stride)
        with ThreadPoolExecutor(12) as pool:
            rows = list(pool.map(row, ids))
    finally:
        src.close()
    return header + struct.pack(f'<{SAMPLES}i', *ids) + b''.join(rows)


def verify(lib, archive, work):
    table = pinned_table()
    work = work.resolve(strict=True)
    lib = lib.resolve(strict=True)
    here = Path(__file__).resolve().parent
    headers = here.parent / 'headers'
    program = work / 'native-ple-parity'
    fixture = work / 'rows'
    hook = work / 'ple-hook.so'
    archive = download(table) if archive is None else archive.read_bytes()
    if len(archive) != table.start + SAMPLES * (4 + table.stride):
        raise ValueError('Invalid reference fixture size')
    if hashlib.sha256(archive).hexdigest() != AUTHENTIC_FIXTURE_SHA256:
        raise ValueError('Reference fixture does not match pinned sample bytes')
    fixture.write_bytes(archive[table.start:])
    ids = struct.unpack_from(f'<{SAMPLES}i', archive, table.start)
    reference = archive[table.start + SAMPLES*4:]
    cc = ['cc','-O2','-Wall','-Wextra','-Werror','-I',str(headers)]
    subprocess.run(cc + [str(here/'test_ple_native_parity.c'),'-L'+str(lib),'-lllama',
                         '-lggml','-lggml-base','-o',str(program)],check=True)
    subprocess.run(cc + ['-shared','-fPIC',str(here/'qwen_expert_pager.c'),'-ldl','-o',str(hook)],check=True)
    with os.fdopen(memfd('pinned-ple-reference', table.size), 'rb') as f:
        os.pwrite(f.fileno(), archive[:table.start], 0)
        for pos,row in enumerate(ids):
            addr = table.start + row * table.stride
            os.pwrite(f.fileno(),reference[pos*table.stride:(pos+1)*table.stride],addr)
        with make_server(f,table,token='parity-fixture') as server:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                with PLEClient(f'http://127.0.0.1:{server.server_port}',table,'parity-fixture') as client:
                    results = []
                    for broken in (False,True):
                        p,c = socket.socketpair()
                        with p,c,os.fdopen(memfd('pinned-ple-live',table.size),'rb') as dest:
                            fd=dest.fileno()
                            p.settimeout(10)
                            header=client.header()
                            os.pwrite(fd,header,0)
                            before=dict(client.stats)
                            env=dict(os.environ,LD_LIBRARY_PATH=str(lib),LD_PRELOAD=str(hook),
                                     IW_PLE_MODEL_FD=str(fd),IW_PLE_CONTROL_FD=str(c.fileno()),IW_PLE_PAGE_WINDOW='1')
                            env.pop('IW_SPARSE_CONTROL_FD',None)
                            # Collect output in a file, not a pipe; 122,880 bytes can fill a pipe.
                            with tempfile.TemporaryFile(dir=work) as out:
                                args=[str(program),str(lib),str(fixture)]+(['no-prefetch'] if broken else [])
                                with subprocess.Popen(args,env=env,pass_fds=(fd,c.fileno()),stdout=out,stderr=subprocess.PIPE) as proc:
                                    c.close()
                                    trace = io.StringIO()
                                    with redirect_stdout(trace):
                                        supply(p,fd,table,client,20*4096,evict=True)
                                    events=[json.loads(line) for line in trace.getvalue().splitlines()]
                                    _, err=proc.communicate(timeout=5)
                                out.seek(0)
                                data=out.read()
                            counts={k:client.stats[k]-before[k] for k in before}
                            if broken:
                                assert proc.returncode==86 and not data and not counts['requests'], err
                                assert b'PLE gather without remote row supply' in err, err
                            else:
                                assert proc.returncode==0 and len(data)==PASSES*BATCH*160*4, err
                                assert counts['requests']==PASSES and counts['response_body_bytes'] > len(reference)
                                assert len(events)==PASSES and events[-1]['evicted_pages_total']>0
                                assert b'IW_PLE rows=16' in err
                            results.append(dict(skipped_prefetch=broken,exit_code=proc.returncode,output_bytes=len(data),
                                                output_sha256=hashlib.sha256(data).hexdigest(),
                                                peak_backing_bytes=max((e['allocated_bytes'] for e in events),default=0),
                                                evicted_pages=events[-1]['evicted_pages_total'] if events else 0,**counts))
            finally:
                server.shutdown()

    return dict(scope='Actual pinned IQ4_NL expert-independent PLE rows; real ggml CPU scheduler and GET_ROWS compared with compact local reference; no model inference.',
                read_rows=SAMPLES, row_bytes=table.stride, native_gather_passes=PASSES, batch=BATCH,
                row_fixture_sha256=hashlib.sha256(archive).hexdigest(), client_cap_bytes=20*4096,
                tests=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend-dir',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,required=True)
    p.add_argument('--archive',type=Path,help='Use previously downloaded authentic fixture (no public weights saved by default)')
    a=p.parse_args()
    with tempfile.TemporaryDirectory(dir=a.work_dir,prefix='native-ple-parity-') as tmp:
        evidence=verify(a.backend_dir,a.archive,Path(tmp))
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':
    main()
