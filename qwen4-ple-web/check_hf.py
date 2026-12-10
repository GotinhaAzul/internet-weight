"""Compare 16 web-reader rows against independent curl Range requests."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time

URL = ("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/"
       "resolve/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce/"
       "ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
# The independent GGUF header lists one tensor at relative offset zero,
# after a 192-byte padded header, with 128 BF16 values per row.
OFFSET, STRIDE = 192, 256
IDS = (17, 10000005, 20000004, 30000003, 40000002, 50000001, 60000000, 70000123,
       80000456, 90000789, 100000000, 110000000, 120000000, 130000000, 140000000, 159999999)


def fetch(row):
    first = OFFSET + row * STRIDE
    # Keep each reference response at most one row, even if the server ignores Range.
    result = subprocess.run(["curl", "--max-time", "45", "--max-filesize", str(STRIDE), "-fsSL",
                             "--range", f"{first}-{first+STRIDE-1}", URL],
                            stdout=subprocess.PIPE, check=True)
    assert len(result.stdout) == STRIDE
    return result.stdout


if __name__ == "__main__":
    start = time.monotonic()
    got = subprocess.check_output([Path(sys.argv[1]).resolve(), "--probe", URL, *map(str, IDS)], timeout=100)
    elapsed = time.monotonic() - start
    with ThreadPoolExecutor(max_workers=8) as pool:
        expected = b"".join(pool.map(fetch, IDS))
    assert got == expected and len(got) == STRIDE * len(IDS)
    print(f"{len(IDS)} BF16 rows, {len(got)} bytes, byte-identical to independent curl ranges.")
    print(f"SHA-256: {sha256(got).hexdigest()}; reader cold + RAM replay: {elapsed:.2f} s.")
