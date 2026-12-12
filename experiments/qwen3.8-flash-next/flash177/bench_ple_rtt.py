"""Measure the PLE HTTP path with injected delay using exact sampled GGUF rows.

This is a localhost experiment. It adds a fixed sleep once per request; it
does not model WAN congestion/TLS, GPU work, real remote disk, or decode speed.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import statistics
import threading
import time

from hf_ranges import ExactRanges
from ple_rows import HEADER_SHA256, PIN, PLEClient, make_server, pinned_table
from run_flash import memfd

STAGES = {'decode_batch':16, 'short_prefill_batch':64}


def prepare():
    table=pinned_table()
    manifest=json.loads(PIN.read_text())
    entry=next(item for item in manifest['siblings'] if item['rfilename'].endswith('00002-of-00002.gguf'))
    src=ExactRanges(f"https://huggingface.co/{manifest['id']}/resolve/{manifest['sha']}/{entry['rfilename']}",entry['size'])
    ids=sorted(random.Random(13047).sample(range(table.rows),max(STAGES.values())))
    try:
        header=src(0,table.start)
        if hashlib.sha256(header).hexdigest()!=HEADER_SHA256:
            raise ValueError('Unexpected source header')
        def read(idx):
            lo=table.start+idx*table.stride
            return src(lo,lo+table.stride)
        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            rows=dict(zip(ids,pool.map(read,ids)))
    finally:
        src.close()
    return table, manifest['sha'], header, rows


def p95(sorted_values):
    return sorted_values[math.ceil(len(sorted_values)*.95)-1]


def run(delays, n):
    table, source, header, rows=prepare()
    output=[]
    with os.fdopen(memfd('ple-rtt-sample',table.size),'rb') as f:
        assert os.pwrite(f.fileno(),header,0)==len(header)
        for idx,payload in rows.items():
            assert os.pwrite(f.fileno(),payload,table.start+idx*table.stride)==len(payload)
        with make_server(f,table) as server:
            requests=[]
            origin=server.RequestHandlerClass
            class Delayed(origin):
                def do_POST(self):
                    # Intentional additive delay; no sleeps in production handler.
                    requests.append(self.client_address)
                    delay=self.server.delay_ms
                    if delay:
                        time.sleep(delay/1000)
                    super().do_POST()
            server.RequestHandlerClass=Delayed
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                for delay in delays:
                    server.delay_ms=delay
                    with PLEClient(f'http://127.0.0.1:{server.server_port}',table) as client:
                        assert bytes(client.header())==header
                        for name,count in STAGES.items():
                            selected=list(rows)[:count]
                            samples=[]
                            requests.clear()
                            for i in range(n+1):
                                # Rotate order across requests so row ordering is exercised.
                                j=i%count
                                batch=selected[j:]+selected[:j]
                                start=time.perf_counter()
                                data=client.fetch(batch)
                                elapsed=(time.perf_counter()-start)*1000
                                if data!=b''.join(rows[idx] for idx in batch):
                                    raise ValueError('Wrong or reordered row bytes')
                                if i:
                                    samples.append(elapsed)
                            if len(requests)!=n+1 or len(set(requests))!=1:
                                raise RuntimeError('Unexpected request count or connection reuse')
                            mid=statistics.median(samples)
                            tail=p95(sorted(samples))
                            remaining=200-tail if name=='decode_batch' else None
                            output.append(dict(stage=name,added_delay_ms=delay, warm_requests=n,
                                               request_bytes=count*4,response_bytes=count*table.stride,
                                               byte_exact=True,single_reused_connection=True,
                                               p50_ms=round(mid,3),p95_ms=round(tail,3),
                                               remaining_local_ms_at_5_tps_p95=round(remaining,3) if remaining is not None else None,
                                               needed_local_tps_at_p95=round(1000/remaining,3) if remaining and remaining>0 else None))
            finally:
                server.shutdown()
    return dict(revision=source,fixture='64 sparse authentic PLE rows; no complete checkpoint',
                source_sha256=hashlib.sha256(b''.join(rows.values())).hexdigest(),
                methodology='Warm loopback keep-alive, fixed additive sleep per POST, no WAN or model inference.',
                measurements=output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=int,default=25)
    p.add_argument('--delays',type=int,nargs='+',default=[0,20,50,80])
    a=p.parse_args()
    if not (20<=a.samples<=100 and 1<=len(a.delays)<=6 and all(0<=i<=250 for i in a.delays)):
        p.error('Use 20–100 requests and 1–6 delays between 0 and 250 ms')
    print(json.dumps(run(a.delays,a.samples),indent=2))
