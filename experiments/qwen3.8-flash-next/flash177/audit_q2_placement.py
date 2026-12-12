"""Count pinned Qwen3.8 FN Q2_0 core tensors by proposed CPU/CUDA placement."""
import argparse
from collections import Counter
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.request import Request, urlopen

from layout import parse
from run_ple_only import CORES, MODEL

REV = 'ed59f92082b1e93c0e96d60a8b11aab089b52f09'
URL = f'https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/{REV}/Q2_0/{MODEL}Q2_0-00001-of-00002.gguf'
CORE_SIZE, CORE_SHA256 = CORES['Q2_0']
FETCH = 8 * 1024**2
GIB = 1024**3
EXPERT_PATTERN = re.compile(r'\.ffn_(up|down|gate|gate_up)_(ch|)exps')
LAYER = re.compile(r'^blk\.(\d+)\.')
OUTPUTS = {'output.weight', 'output_hc_down.weight', 'output_hc_norm.weight', 'output_hc_up.weight'}


def fetch_prefix():
    parts = []
    for start in (0, FETCH):
        end = start + FETCH - 1
        req = Request(f'{URL}?iwlayout={start}-{end}', headers={
            'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity',
        })
        with urlopen(req, timeout=40) as r:
            if (r.status != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{CORE_SIZE}'
                    or r.headers.get('Content-Encoding', 'identity') != 'identity'
                    or not r.geturl().startswith('https://')):
                raise ValueError('Unexpected response for pinned GGUF prefix.')
            data = r.read(FETCH + 1)
        if len(data) != FETCH:
            raise ValueError('Wrong length for pinned GGUF prefix.')
        parts.append(data)
    return b''.join(parts)


def audit(prefix, lib):
    meta, header_size, entries = parse(prefix)
    if (meta.get('general.architecture'), meta.get('qwen4exp.block_count'),
            meta.get('qwen4exp.expert_count'), meta.get('qwen4exp.expert_used_count'),
            meta.get('split.no'), meta.get('split.count'), len(entries)) != ('qwen4exp',48,512,10,0,2,1223):
        raise ValueError('This audit is only for the pinned Q2_0 core.')
    if {n for n, *_ in entries if not LAYER.match(n)} != OUTPUTS | {'token_embd.weight'}:
        raise ValueError('Unexpected global tensor, re-audit the model placement.')
    lib.ggml_row_size.argtypes = [C.c_int, C.c_int64]
    lib.ggml_row_size.restype = C.c_size_t
    lib.ggml_type_name.argtypes = [C.c_int]
    lib.ggml_type_name.restype = C.c_char_p
    lib.ggml_blck_size.argtypes = [C.c_int]
    lib.ggml_blck_size.restype = C.c_int64
    per_layer_experts = Counter()
    types = Counter()
    ranges = []
    total = expert_total = embedding = 0
    names = set()
    for name, shape, q, offset in entries:
        if name in names or not 0 <= q < 44 or not 1 <= len(shape) <= 4 or any(x < 1 for x in shape):
            raise ValueError(f'Unexpected descriptor {name}')
        names.add(name)
        block = lib.ggml_blck_size(q)
        if block < 1 or shape[0] % block:
            raise ValueError(f'Invalid quantized row shape {name}')
        size = lib.ggml_row_size(q, shape[0]) * math.prod(shape[1:])
        begin = header_size + offset
        ranges.append((begin, begin + size))
        total += size
        types[lib.ggml_type_name(q).decode()] += size
        if name == 'token_embd.weight':
            embedding = size
        layer = LAYER.match(name)
        if layer and EXPERT_PATTERN.search(name):
            if q != 42 or len(shape) != 3 or shape[-1] != 512 or size % 512:
                raise ValueError(f'Unexpected expert packing {name}')
            per_layer_experts[int(layer[1])] += size
            expert_total += size
    if sorted(per_layer_experts) != list(range(48)):
        raise ValueError('Missing expert blocks')
    last = header_size
    for start, stop in sorted(ranges):
        if not last <= start < stop <= CORE_SIZE:
            raise ValueError('Overlapping tensor ranges or tensor beyond shard')
        last = stop
    plans = []
    for n in range(49):
        cpu_experts = sum(per_layer_experts[i] for i in range(n))
        cpu_raw = cpu_experts + embedding
        cuda_raw = total - cpu_raw
        plans.append({'cpu_moe_layers': n, 'cpu_raw_tensor_bytes': cpu_raw,
                      'cuda_raw_tensor_bytes': cuda_raw,
                      'nominal_host_remaining_gib': round(32 - cpu_raw / GIB, 4),
                      'nominal_vram_remaining_gib': round(16 - cuda_raw / GIB, 4),
                      'cpu_expert_selected_payload_bytes_per_position': cpu_experts // 512 * 10})
    candidates = [x for x in plans if x['cpu_raw_tensor_bytes'] <= 29 * GIB and x['cuda_raw_tensor_bytes'] <= 13 * GIB]
    return {'scope': 'Verified GGUF prefix plus pinned GGML row sizes. Estimates only, one CUDA GPU, -ngl all, no expert GPU cache.',
            'checkpoint_prefix_bytes_fetched': len(prefix), 'gguf_header_aligned_bytes': header_size,
            'gguf_header_sha256': hashlib.sha256(prefix[:header_size]).hexdigest(),
            'checkpoint_lfs_sha256_not_locally_verified': CORE_SHA256,
            'core_shard_bytes': CORE_SIZE, 'core_tensor_bytes': total,
            'non_tensor_file_bytes': CORE_SIZE - total, 'num_core_tensors': len(entries),
            'core_tensor_bytes_by_storage_type': dict(types), 'all_expert_tensor_bytes': expert_total,
            'cpu_embedding_tensor_bytes': embedding,
            'cpu_expert_layer_bytes': dict(sorted(per_layer_experts.items())),
            'static_candidate_cpu_moe_range_with_3gib_reserve_each': [x['cpu_moe_layers'] for x in candidates],
            'plans': plans}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--libggml-base', type=Path, required=True, help='Pinned b13046 library')
    p.add_argument('--prefix', type=Path, help='Use a locally saved prefix instead of two 8 MiB range GETs')
    a = p.parse_args()
    prefix = a.prefix.read_bytes() if a.prefix else fetch_prefix()
    if len(prefix) != 2 * FETCH:
        p.error('Expected the first 16 MiB of the pinned core.')
    print(json.dumps(audit(prefix, C.CDLL(str(a.libggml_base.resolve(strict=True)))), indent=2))


if __name__ == '__main__':
    main()
