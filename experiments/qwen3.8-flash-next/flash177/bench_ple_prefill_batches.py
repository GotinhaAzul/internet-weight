"""Isolate how serialized PLE batch size affects the prefill path at nonzero RTT."""
from dataclasses import asdict
import hashlib
import json
import os
import random
import statistics
import threading
import time

from ple_rows import PLEClient, make_server, pinned_table
from run_flash import memfd
from run_ple_only import PLEPageWindow

PROMPT_LENGTH = 512
HEADS = 16
TRIALS = 5
SEED = 177038
CAP = 192 * 1024**2


def payload(idx):
    return hashlib.shake_128(idx.to_bytes(4,'little')).digest(90)


def replay(server, table, stream, ubatch):
    with os.fdopen(memfd('ple-prefill-replay-client',table.size),'rb') as fd:
        cache=PLEPageWindow(fd.fileno(),table,CAP)
        with PLEClient(f'http://127.0.0.1:{server.server_port}',table) as client:
            # Establish TCP outside measured window, not fetching any rows.
            client.client.get(client.base+'/warm').raise_for_status()
            connection=server.warm_client
            before=time.perf_counter()
            for i in range(0,len(stream),ubatch*HEADS):
                cache.install(stream[i:i+ubatch*HEADS],client)
            elapsed=(time.perf_counter()-before)*1000
            assert set(stream)==cache.seen
            assert cache.evicted==0, 'Artificial pressure would change request volume'
            assert client.stats['requests']==PROMPT_LENGTH//ubatch
            assert server.measure_clients=={connection}
            for idx in stream:
                assert os.pread(fd.fileno(),90,table.start+90*idx)==payload(idx)
            return elapsed,os.fstat(fd.fileno()).st_blocks*512,dict(client.stats)


def main():
    table=pinned_table()
    stream=random.Random(SEED).sample(range(table.rows),PROMPT_LENGTH*HEADS)
    report=[]
    with os.fdopen(memfd('ple-prefill-replay-reference',table.size),'rb') as f:
        for idx in stream:
            assert os.pwrite(f.fileno(),payload(idx),table.start+90*idx)==90
        with make_server(f,table) as server:
            parent=server.RequestHandlerClass
            class Delayed(parent):
                def do_GET(self):
                    if self.path != '/warm':
                        return super().do_GET()
                    self.server.warm_client=self.client_address
                    self.server.measure_clients=set()
                    self.send_response(204)
                    self.send_header('Content-Length','0')
                    self.end_headers()

                def do_POST(self):
                    self.server.measure_clients.add(self.client_address)
                    time.sleep(self.server.injected_ms/1000)
                    return super().do_POST()
            server.RequestHandlerClass=Delayed
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                for delay in (50,100):
                    server.injected_ms=delay
                    bucket={n:[] for n in (32,128,256)}
                    for trial in range(TRIALS):
                        order=list(bucket)
                        if trial%2:
                            order.reverse()
                        for n in order:
                            bucket[n].append(replay(server,table,stream,n))
                    for n, results in bucket.items():
                        times=[round(x[0],3) for x in results]
                        assert all(x[1:]==results[0][1:] for x in results)
                        report.append(dict(added_delay_ms=delay,ubatch_tokens=n,
                                           samples_ms=times,median_ms=statistics.median(times),
                                           max_ms=max(times),backing_bytes=results[0][1],
                                           verified_exact_rows_per_trial=len(stream),**results[0][2]))
            finally:
                server.shutdown()
    print(json.dumps(dict(scope='Production HTTP row protocol and memfd writes; 512 generated token positions, 16 distinct generated rows each. '
               'Fixed additive delay per POST, localhost only. No Qwen graph, CPU/GPU prefill or disk timed.',
               prompt_positions=PROMPT_LENGTH,heads_per_position=HEADS,table_shape=asdict(table),
               trial_count=TRIALS,seed=SEED,results=report),indent=2))


if __name__=='__main__':
    main()
