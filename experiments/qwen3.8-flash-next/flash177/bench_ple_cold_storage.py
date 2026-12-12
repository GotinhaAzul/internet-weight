"""Measure exact row gathering from warm and guest-page-cold file storage."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import tempfile
import time

from q2_residency import page_vector

MIB=1024**2
START=192
STRIDE=90


def read_bytes():
    for line in Path('/proc/self/io').read_text().splitlines():
        if line.startswith('read_bytes:'):
            return int(line.split()[1])
    raise RuntimeError('Missing Linux physical I/O counter')


def gather(fd, ids, executor):
    def part(seq):
        return b''.join(os.pread(fd,STRIDE,START+STRIDE*i) for i in seq)
    if executor is None:
        return part(ids)
    chunk=(len(ids)+3)//4
    return b''.join(executor.map(part,[ids[i:i+chunk] for i in range(0,len(ids),chunk)]))


def measure(fd,size,ids,expected,page,executor,cold):
    pages=set()
    for idx in ids:
        offset=START+STRIDE*idx
        pages.update(range(offset//page,(offset+STRIDE-1)//page+1))
    if cold:
        os.posix_fadvise(fd,0,size,os.POSIX_FADV_DONTNEED)
    else:
        assert gather(fd, ids, None)==expected
    bitmap=page_vector(fd,size)
    before_hits=sum(bitmap[p] for p in pages)
    if (cold and before_hits) or (not cold and before_hits!=len(pages)):
        raise RuntimeError(f'Cannot certify {"cold" if cold else "warm"} device cache sample: {before_hits}/{len(pages)} pages resident.')
    b0=read_bytes()
    t0=time.perf_counter()
    result=gather(fd,ids,executor)
    elapsed=(time.perf_counter()-t0)*1000
    physical=read_bytes()-b0
    assert len(expected)==len(ids)*STRIDE and result==expected
    if cold and physical<len(pages)*page:
        raise RuntimeError('Guest I/O counter did not observe all cold pages being read.')
    return dict(ms=round(elapsed,6),process_read_bytes=physical,distinct_pages=len(pages),
                resident_pages_before=before_hits)


def summarize(cases):
    ordered=sorted(c['ms'] for c in cases)
    return dict(median_ms=round(statistics.median(ordered),6),
                p95_ms=ordered[math.ceil(len(ordered)*.95)-1],
                median_process_read_bytes=statistics.median(c['process_read_bytes'] for c in cases),
                trials=cases)


def bench(work,size,trials):
    if shutil.disk_usage(work).free < size+64*MIB:
        raise RuntimeError('Leave at least 64 MiB disk headroom after creating the isolated fixture.')
    page=os.sysconf('SC_PAGE_SIZE')
    total_rows=(size-START)//STRIDE
    rng=random.Random(177)
    keys={}
    for count in (16,512):
        keys[count]=[rng.sample(range(total_rows),count) for _ in range(trials)]
    with tempfile.TemporaryFile(dir=work) as fixture, ThreadPoolExecutor(4) as executor:
        for _ in range(size//MIB):
            fixture.write(os.urandom(MIB))
        fixture.flush()
        os.fsync(fixture.fileno())
        fd=fixture.fileno()
        os.posix_fadvise(fd,0,size,os.POSIX_FADV_RANDOM)
        out=[]
        # Worker startup isn't on the server request path.
        list(executor.map(lambda i: i, range(32)))
        for count,batches in keys.items():
            collected={(cold,w):[] for cold in (False,True) for w in (1,4)}
            for j,ids in enumerate(batches):
                expected=gather(fd,ids,None)
                order=list(collected)
                rng.shuffle(order)
                for cold,w in order:
                    collected[cold,w].append(measure(fd,size,ids,expected,page,
                                                    None if w==1 else executor,cold))
            for (cold,w),cases in collected.items():
                out.append(dict(rows=count,request_workers=w,cold_guest_file_cache=cold,
                                response_body_bytes=count*STRIDE,**summarize(cases)))
    return dict(scope='64 MiB owned disposable file on selected Linux filesystem; generated 90-byte rows, random exact offsets, '
                'pread gather only. Page residency checked with mincore. No HTTP/WAN, S3, full PLE file or Qwen model.',
                page_bytes=page,fixture_bytes=size,per_case_trials=trials,results=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir',type=Path,required=True,help='Disk-backed directory owned by you (not tmpfs)')
    p.add_argument('--trials',type=int,default=24)
    a=p.parse_args()
    if not 10<=a.trials<=50:
        p.error('Use 10 to 50 trials per case.')
    print(json.dumps(bench(a.work_dir,64*MIB,a.trials),indent=2))
