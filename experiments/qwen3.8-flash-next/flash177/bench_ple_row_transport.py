"""Compare 16 sampled, pinned PLE rows byte-for-byte with a warm HTTP reply.

This fetches only one header and 16 rows, then uses a sparse memory fixture.
It does not start a model, download a full checkpoint, or measure real WAN serving.
"""
import concurrent.futures
import hashlib
import json
import os
import random
import statistics
import threading
import time

from hf_ranges import ExactRanges
from ple_rows import PIN, PLEClient, make_server, pinned_table
from run_flash import memfd


def main():
    table = pinned_table()
    manifest = json.loads(PIN.read_text())
    entry = next(e for e in manifest['siblings'] if e['rfilename'].endswith('00002-of-00002.gguf'))
    url = f"https://huggingface.co/{manifest['id']}/resolve/{manifest['sha']}/{entry['rfilename']}"
    src = ExactRanges(url, entry['size'])
    ids = sorted(random.Random(13046).sample(range(table.rows), 16))
    start = time.monotonic()
    try:
        header = src(0, table.start)
        def row(idx):
            begin = table.start + idx * table.stride
            return src(begin, begin + table.stride)
        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            rows = list(pool.map(row, ids))
    finally:
        src.close()
    preparation = time.monotonic() - start
    with os.fdopen(memfd('ple-reference-fixture', table.size), 'rb') as f:
        assert os.pwrite(f.fileno(), header, 0) == len(header)
        for i, payload in zip(ids, rows):
            assert os.pwrite(f.fileno(), payload, table.start + i * table.stride) == len(payload)
        with make_server(f, table, token='sample-only-test') as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with PLEClient(f'http://127.0.0.1:{server.server_port}', table, token='sample-only-test') as client:
                    assert bytes(client.header()) == header
                    times = []
                    for _ in range(61):
                        before = time.monotonic()
                        data = client.fetch(ids)
                        times.append((time.monotonic()-before)*1000)
                        assert data == b''.join(rows)
            finally:
                server.shutdown()
    print(json.dumps(dict(revision=manifest['sha'],sample_rows=len(ids),row_bytes=table.stride,
        request_body_bytes=len(ids)*4,response_body_bytes=len(data),
        reference_rows_sha256=hashlib.sha256(data).hexdigest(),byte_exact=True,
        cdn_header_and_sample_setup_s=round(preparation,3),first_local_post_ms=round(times[0],3),
        warm_loopback_posts=60,warm_p50_ms=round(statistics.median(times[1:]),3),warm_p95_ms=round(sorted(times[1:])[56],3),
        caveat='Real pinned GGUF rows. Sample-only memory fixture, loopback HTTP, not WAN, storage, full inference or token speed.'),indent=2))


if __name__ == '__main__':
    main()
