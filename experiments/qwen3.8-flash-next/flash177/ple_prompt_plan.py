"""Exact PLE row requirement planner for one fresh text sequence, no inference."""
import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess

from audit_q2_placement import FETCH
from layout import TYPES, parse
from ple_rows import MAX_ROWS, pinned_table
from q2_residency import HEADER_SHA256

PREFIX='qwen4exp.ple.'
FIELDS={'ngram_size':4,'heads_per_ngram':4,'eos_token_id':4,
        'layer_multipliers':9,'head_offsets':9,'head_vocab_sizes':9}
MASK=(1<<64)-1


@dataclass(frozen=True)
class PLEPlan:
    eos: int
    multipliers: tuple
    offsets: tuple
    sizes: tuple

    def rows(self, tokens, *, previous=()):
        """Apply pinned hash with the same oldest-to-newest history semantics."""
        history=list(previous[-2:])
        for token in tokens:
            if type(token) is not int or not 0<=token<248320:
                raise ValueError('Text planner requires valid tokenizer IDs.')
            last, prior=(list(history[::-1])+[self.eos,self.eos])[:2]
            last=self.eos if last<0 else last
            prior=self.eos if last==self.eos or prior<0 else prior
            mix2=((token*self.multipliers[0])^(last*self.multipliers[1]))&MASK
            mix3=(mix2^(prior*self.multipliers[2]))&MASK
            yield tuple((mix2 if h<8 else mix3)%size+self.offsets[h]
                        for h,size in enumerate(self.sizes))
            history=(history+[token])[-2:]


def load_plan(prefix):
    meta,header,_=parse(prefix)
    if meta.get('general.architecture')!='qwen4exp' or hashlib.sha256(prefix[:header]).hexdigest()!=HEADER_SHA256:
        raise ValueError('Expected the exact pinned Qwen Q2_0 checkpoint header.')
    f=io.BytesIO(prefix)
    def n(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
    def string():
        return f.read(n('Q')).decode()
    def skip(typ,count=1):
        if typ in TYPES:
            f.seek(count*struct.calcsize('<'+TYPES[typ]),1)
        elif typ==8:
            for _ in range(count):
                length=n('Q')
                f.seek(length,1)
        elif typ==9 and count==1:
            sub=n('I')
            skip(sub,n('Q'))
        else:
            raise ValueError(f'Unexpected GGUF metadata type {typ}')
    f.seek(16)
    count=n('Q')
    values={}
    for _ in range(count):
        key=string()
        typ=n('I')
        name=key[len(PREFIX):] if key.startswith(PREFIX) else ''
        if name not in FIELDS:
            skip(typ)
            continue
        if typ!=FIELDS[name]:
            raise ValueError(f'Unexpected type for {name}')
        if typ==9:
            sub=n('I')
            length=n('Q')
            if sub not in (4,10) or length not in (3,16):
                raise ValueError(f'Unexpected PLE array shape: {name}')
            values[name]=tuple(n(TYPES[sub]) for _ in range(length))
        else:
            values[name]=n(TYPES[typ])
    if set(values)!=set(FIELDS) or values['ngram_size']!=3 or values['heads_per_ngram']!=8:
        raise ValueError('Unexpected PLE metadata geometry.')
    mult,offs,sizes=(values[k] for k in ('layer_multipliers','head_offsets','head_vocab_sizes'))
    table=pinned_table()
    if len(mult)!=3 or len(offs)!=16 or len(sizes)!=16 or any(
            not n or a+n>table.rows for a,n in zip(offs,sizes,strict=True)):
        raise ValueError('PLE heads point outside the pinned row shard.')
    return PLEPlan(values['eos_token_id'],mult,offs,sizes)


def tokens_from_native(binary, core, text):
    env={k:v for k,v in os.environ.items() if not k.startswith('LLAMA_ARG_')
         and k not in {'LD_PRELOAD','LD_LIBRARY_PATH','HF_TOKEN'}}
    env['LD_LIBRARY_PATH']=str(binary.parent)
    ver=subprocess.run([str(binary),'--version'],env=env,capture_output=True,text=True,check=True,timeout=10)
    if '(build 13046, commit 90cbf22e9)' not in (ver.stdout+ver.stderr):
        raise ValueError('Expected pinned llama-tokenize b13046')
    native=subprocess.run([str(binary),'--model',str(core),'--ids','--stdin','--offline'],
                          input=text,env=env,capture_output=True,text=True,check=True,timeout=30)
    ids=json.loads(native.stdout)
    if not isinstance(ids,list) or not ids:
        raise ValueError('No tokens were returned.')
    return ids


def compare_chunking(plan, tokens):
    rows=list(plan.rows(tokens))
    for step in (1,7,32,128):
        rebuilt=[]
        for i in range(0,len(tokens),step):
            rebuilt.extend(plan.rows(tokens[i:i+step],previous=tokens[max(0,i-2):i]))
        if rebuilt!=rows:
            raise AssertionError('Row mismatch across microbatch boundaries')
    all_rows={idx for row in rows for idx in row}
    return {
        'token_count':len(rows),'unique_ple_rows':len(all_rows),'response_bytes_if_deduped':90*len(all_rows),
        'sample_assuming_max_rows_per_post':(len(all_rows)+MAX_ROWS-1)//MAX_ROWS,
        'row_order_sha256':hashlib.sha256(b''.join(struct.pack('<16I',*row) for row in rows)).hexdigest(),
        'chunks_exact_for_sizes':[1,7,32,128],
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--core',type=Path,required=True)
    p.add_argument('--tokenize',type=Path,required=True,help='Pinned llama-tokenize executable')
    p.add_argument('--prompts',type=Path,required=True,help='UTF-8, one fresh prompt per nonempty line')
    a=p.parse_args()
    core=a.core.resolve(strict=True)
    with core.open('rb') as f:
        plan=load_plan(f.read(2*FETCH))
    samples=[]
    for prompt in a.prompts.read_text().splitlines():
        if prompt.strip():
            tokens=tokens_from_native(a.tokenize.resolve(strict=True),core,prompt)
            samples.append(compare_chunking(plan,tokens))
    if not samples:
        p.error('No prompts found.')
    t,past=14,2
    assert list(plan.rows([t],previous=[past,plan.eos]))==list(plan.rows([t]))
    # EOS as current token retains access to previous context.
    assert list(plan.rows([plan.eos],previous=[past]))!=list(plan.rows([plan.eos]))
    assert list(plan.rows([t],previous=[-1,past]))==list(plan.rows([t],previous=[past]))
    print(json.dumps({'scope':'Exact planner arithmetic from pinned Q2_0 headers and native b13046 tokenizer before inference. '
                    'Synthetic English prompts. No serving, KV history, row demand match to live Qwen graph, or TTFT.',
                    'eos_token_id':plan.eos,'per_position_rows':16,'eos_and_missing_history_checks':True,
                    'samples':samples},indent=2))


if __name__=='__main__':
    main()
