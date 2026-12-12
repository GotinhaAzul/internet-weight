"""Run matched, sequential local/remote Qwen parity and chat-speed trials."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

import httpx

from chat_probe import PROMPTS, probe
from process_receipt import ProcessReceipt
from ple_rows import open_verified, pinned_table
from run_ple_only import CORES, MODEL, check_core, server_command

WARM = 'Continue this list of fruit names with at least eight items: apple, peach, mango,'


def available_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        return s.getsockname()[1]


def clean_env(backend, work):
    # Do not let persistent backend env options or prior test preloads alter A/B settings.
    env={k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_ARG_', 'IW_SPARSE_', 'IW_PLE_'))
         and k not in {'LD_PRELOAD','LD_LIBRARY_PATH','HF_TOKEN'}}
    env.update(LD_LIBRARY_PATH=str(backend.parent), TMPDIR=str(work))
    return env


def stop(proc):
    # The remote controller runs llama-server as a child in the same private process group.
    # SIGINT lets the controller publish its HTTP receipt in its finally block.
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGINT)
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=5)


def execute(cmd, env, port, prompts, a, logfile):
    base=f'http://127.0.0.1:{port}'
    with logfile.open('wb') as log, httpx.Client(timeout=a.timeout,trust_env=False,follow_redirects=False) as c:
        t0=time.monotonic()
        proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        sampling=ProcessReceipt(proc.pid) if a.sample_resources else nullcontext()
        try:
            with sampling as sampler:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f'llama-server exited before /health ready (code {proc.returncode}); check {logfile.name}')
                    try:
                        status=c.get(base+'/health',timeout=1)
                        if status.status_code==200 and status.json().get('status')=='ok':
                            break
                    except (httpx.RequestError,ValueError):
                        pass
                    if time.monotonic()-t0>a.startup_timeout:
                        raise TimeoutError('Server did not become ready before the startup deadline.')
                    time.sleep(.15)
                ready=time.monotonic()-t0
                warm=probe(c,base,WARM,a.timeout,n_predict=8)
                if not warm['complete_stream'] or warm['token_ids_observed']<1:
                    raise RuntimeError('Warm-up did not finish cleanly with tokens.')
                if sampler is not None:
                    sampler.phase='measured_prompts'
                records=[]
                trial_windows=[]
                for prompt in prompts:
                    if proc.poll() is not None:
                        raise RuntimeError(f'llama-server exited during trials; check {logfile.name}')
                    started=time.monotonic_ns()
                    records.append(probe(c,base,prompt,a.timeout))
                    trial_windows.append((started,time.monotonic_ns()))
        finally:
            stop(proc)
    record={'load_to_healthy_s':ready,'warmup_ids':warm['token_ids_observed'],'trials':records}
    if a.sample_resources:
        record['linux_resource_receipt']=sampling.report()
    return record,trial_windows


def supplied_rows(logfile, windows):
    # Only nonempty batches within a specific request count, not warm-up,
    # preload or cache-only batches. The controller timestamps before ACK.
    receipts=[dict(batches=0,response_body_bytes=0) for _ in windows]
    with logfile.open('rb') as stream:
        for raw in stream:
            if not raw.startswith(b'{') or b'"ple_batch"' not in raw:
                continue
            event=json.loads(raw)
            if event.get('event')!='ple_batch':
                continue
            timestamp=event.get('supplied_at_ns')
            size=event.get('data_bytes')
            if type(timestamp) is not int or type(size) is not int or size<=0:
                continue
            for (start,end), receipt in zip(windows,receipts,strict=True):
                if start<=timestamp<=end:
                    receipt['batches']+=1
                    receipt['response_body_bytes']+=size
                    break
    return {'batches':sum(r['batches'] for r in receipts),
            'response_body_bytes':sum(r['response_body_bytes'] for r in receipts),
            'per_prompt':receipts}


def verdict(left, right, receipt, *, smoke=False):
    def valid(r):
        timing=r.get('server_timings')
        return (r.get('complete_stream') and not r.get('truncated') and r.get('later_ids',0)>=32 and
                isinstance(timing,dict) and timing.get('cache_n')==0 and timing.get('prompt_n',0)>0)
    keys=('prompt_sha256','token_ids_observed','stream_token_sha256','stream_text_sha256')
    pairs=[]
    for a,b in zip(left,right,strict=True):
        same=all(a.get(k) is not None and a[k]==b.get(k) for k in keys)
        both=bool(valid(a) and valid(b))
        same_input_size=(a.get('server_timings') or {}).get('prompt_n')==(b.get('server_timings') or {}).get('prompt_n')
        pairs.append({'prompt_sha256':a['prompt_sha256'],'same_input_tokens':same_input_size,
                      'both_complete_and_long':both,'exact_output':same,
                      'remote_speed_pass':bool(b.get('met_chat_target'))})
    distinct=len({p['prompt_sha256'] for p in pairs})==len(pairs)>=3
    parity=distinct and all(p['same_input_tokens'] and p['both_complete_and_long'] and p['exact_output'] for p in pairs)
    by_prompt=receipt.get('per_prompt', [])
    remote=(len(by_prompt)==len(pairs)>0 and
            all(r['batches']>0 and r['response_body_bytes']>0 for r in by_prompt))
    for i,pair in enumerate(pairs):
        pair['remote_payload_observed']=bool(i<len(by_prompt) and
                                             by_prompt[i]['response_body_bytes']>0)
    return {'pairs':pairs,'same_greedy_output':bool(parity),'remote_rows_observed':remote,
            'meets_full_qwen_target':not smoke and parity and remote and all(p['remote_speed_pass'] for p in pairs)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',type=Path,required=True)
    p.add_argument('--core',type=Path)
    p.add_argument('--ple-local',type=Path)
    p.add_argument('--ple-row-url')
    p.add_argument('--hook',type=Path)
    p.add_argument('--quant',choices=CORES)
    p.add_argument('--smoke-model',type=Path,help='Compare two local runs on a small model; never reports Qwen success')
    p.add_argument('--prompts',type=Path,help='UTF-8, one novel prompt per line')
    p.add_argument('--work-dir',type=Path,required=True)
    p.add_argument('--context',type=int,default=2048)
    p.add_argument('--gpu-layers',default='0')
    p.add_argument('--cpu-moe-layers',type=int,default=0)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--prefill-ubatch',type=int,choices=(32,64,128,256),default=32)
    p.add_argument('--sample-resources',action='store_true',
                   help='Diagnostic Linux process-group PSS/RSS and IO sampling; recheck speed without it')
    p.add_argument('--timeout',type=int,default=90)
    p.add_argument('--startup-timeout',type=int,default=180)
    a=p.parse_args()
    smoke=a.smoke_model is not None
    if smoke and any((a.core,a.ple_local,a.ple_row_url,a.hook,a.quant)):
        p.error('Smoke model cannot be grouped with target checkpoint arguments.')
    if not smoke and not all((a.core,a.ple_local,a.ple_row_url,a.hook,a.quant)):
        p.error('Provide --core, --ple-local, --ple-row-url, --hook and --quant.')
    if not (256<=a.context<=8192 and 0<=a.cpu_moe_layers<=48 and 1<=a.threads<=128
            and 3<=a.timeout<=3600 and 5<=a.startup_timeout<=3600
            and a.gpu_layers in {'all',*(str(n) for n in range(49))}):
        p.error('Invalid model placement or time budget.')
    prompts=tuple(x for x in a.prompts.read_text().splitlines() if x.strip()) if a.prompts else PROMPTS
    if len(prompts)<3 or len(set(prompts))!=len(prompts) or WARM in prompts:
        p.error('Use at least three distinct prompts; do not reuse the warm-up prompt.')
    backend=a.backend.resolve(strict=True)
    work=a.work_dir.resolve(strict=True)
    env=clean_env(backend,work)
    ver=subprocess.run([str(backend),'--version'],env=env,capture_output=True,text=True,timeout=15,check=True)
    if "(build 13046, commit 90cbf22e9)" not in (ver.stdout+ver.stderr):
        p.error('Expected pinned llama-server build b13046.')
    check_s=0
    if smoke:
        core=a.smoke_model.resolve(strict=True)
    else:
        if len(Path('/proc/swaps').read_text().splitlines())!=1:
            p.error('The remote runner requires no active Linux swap.')
        core=a.core.resolve(strict=True)
        checked_at=time.monotonic()
        check_core(core,a.quant,True)
        with open_verified(a.ple_local.resolve(strict=True),pinned_table()):
            pass
        check_s=time.monotonic()-checked_at
    receipt={'batches':0,'response_body_bytes':0}
    with tempfile.TemporaryDirectory(prefix='paired-',dir=work) as tmp:
        tmp=Path(tmp)
        if smoke:
            model=core
        else:
            model=tmp/f'{MODEL}{a.quant}-00001-of-00002.gguf'
            model.symlink_to(core)
            (tmp/f'{MODEL}{a.quant}-00002-of-00002.gguf').symlink_to(a.ple_local.resolve(strict=True))
        a.port=available_port()
        local,_=execute(server_command(backend,model,a,'paired-local'),env,a.port,prompts,a,work/'pair-local.log')
        a.port=available_port()
        if smoke:
            cmd=server_command(backend,model,a,'paired-smoke-control')
        else:
            cmd=[sys.executable,str(Path(__file__).with_name('run_ple_only.py')),
                 '--backend',str(backend),'--hook',str(a.hook.resolve(strict=True)),
                 '--core',str(core),'--quant',a.quant,'--ple-row-url',a.ple_row_url,
                 '--work-dir',str(tmp),'--context',str(a.context),'--port',str(a.port),
                 '--gpu-layers',a.gpu_layers,'--cpu-moe-layers',str(a.cpu_moe_layers),'--threads',str(a.threads),
                 '--prefill-ubatch',str(a.prefill_ubatch)]
            if os.environ.get('IW_PLE_TOKEN'):
                env['IW_PLE_TOKEN']=os.environ['IW_PLE_TOKEN']
        candidate,windows=execute(cmd,env,a.port,prompts,a,work/'pair-candidate.log')
        if not smoke:
            receipt=supplied_rows(work/'pair-candidate.log',windows)
    result=verdict(local['trials'],candidate['trials'],receipt,smoke=smoke)
    result['passed_timing_and_parity_with_sampling']=a.sample_resources and result['meets_full_qwen_target']
    if a.sample_resources:
        result['meets_full_qwen_target']=False
    print(json.dumps({'scope':'local smoke, not Qwen' if smoke else 'matched same-shard Qwen3.8 FN',
         'build':13046,'quant':a.quant,'pinned_core_sha256':CORES[a.quant][1] if not smoke else None,
         'weight_verification_s':check_s,'load_is_not_cold_os_cache':True,'resource_instrumented':a.sample_resources,
         'settings':{k:getattr(a,k) for k in ('context','cpu_moe_layers','gpu_layers','threads','prefill_ubatch')},
         'local':local,'candidate':candidate,'row_receipt':receipt,**result},indent=2))
    return int(not result['same_greedy_output' if smoke else 'passed_timing_and_parity_with_sampling' if a.sample_resources else 'meets_full_qwen_target'])


if __name__=='__main__':
    raise SystemExit(main())
