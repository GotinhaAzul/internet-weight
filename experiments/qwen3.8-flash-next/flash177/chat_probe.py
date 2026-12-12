"""Measure client-visible TTFT and 32-token decode on a warm local llama-server."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

PROMPTS = [
    'Explain how a bicycle gear shifts under load, then list three practical tips. Write at least 170 words.\n\nAnswer:',
    'Write a 180-word story about an apprentice clockmaker repairing a lighthouse beacon.\n\nStory:',
    'Explain the distinction between a race condition and a deadlock, with concrete examples. Write at least 170 words.\n\nAnswer:',
]


def probe(client, base, prompt, timeout, *, n_predict=40):
    data = {'prompt':prompt,'n_predict':n_predict,'temperature':0,'stream':True,
            'return_tokens':True,'cache_prompt':False}
    t0 = time.monotonic()
    text_started = None
    first_ids = None
    mins = []
    early_after_text = 0
    accumulated = 0
    stop = None
    started_count = 0
    token_digest = hashlib.sha256()
    text_digest = hashlib.sha256()
    with client.stream('POST', base.rstrip('/')+'/completion',json=data) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            now = time.monotonic()
            if now-t0 > timeout:
                raise TimeoutError('Trial exceeded its time budget')
            if line.startswith('data:'):
                payload=line[5:].strip()
                if payload=='[DONE]':
                    break
                chunk=json.loads(payload)
                if chunk.get('error'):
                    raise ValueError('Backend returned a streaming error')
                if chunk.get('stop') is True:
                    # The final event has separate accounting and may repeat IDs.
                    stop=chunk
                    break
                ids=chunk.get('tokens') or []
                if not isinstance(ids,list) or not all(type(i) is int for i in ids):
                    raise ValueError('Missing or invalid per-chunk token IDs')
                accumulated+=len(ids)
                for token_id in ids:
                    token_digest.update((str(token_id)+',').encode())
                content=chunk.get('content','')
                if not isinstance(content,str):
                    raise ValueError('Invalid streaming text')
                text_digest.update(content.encode())
                if ids and first_ids is None:
                    first_ids=now
                if text_started is None and content.strip():
                    text_started=now
                    # Count only token IDs received strictly after visible text starts.
                    # Not crediting IDs coalesced into the first text chunk is conservative.
                    started_count=accumulated
                elif text_started is not None and ids:
                    early_after_text += len(ids)
                    mins.append((early_after_text,now-text_started))
    ts=next((s for count,s in mins if count>=32),None)
    first=(text_started-t0) if text_started is not None else None
    # A chunk may contain several IDs; conservatively count exactly 32 later IDs.
    speed=32/ts if ts and ts>0 else None
    timings=stop.get('timings') if stop else None
    cached=timings.get('cache_n',0) if isinstance(timings,dict) else 0
    output={'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'ttft_s':first,
            'first_token_id_s':first_ids-t0 if first_ids is not None else None,
            'stream_token_sha256':token_digest.hexdigest(),'stream_text_sha256':text_digest.hexdigest(),
            'token_ids_observed':accumulated,'token_ids_at_first_text':started_count,
            'later_ids':early_after_text,'decode_32_s':ts,'decode_tps':speed,
            'complete_stream':bool(stop),'truncated':bool(stop and stop.get('truncated')),'server_timings':timings,'prompt_cache_tokens':cached,
            'met_chat_target': bool(stop and cached==0 and not stop.get('truncated') and first is not None and first<=2 and speed is not None and speed>=5)}
    return output


def main():
    import httpx
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',default='http://127.0.0.1:8080')
    p.add_argument('--prompts',type=Path,help='Optional UTF-8 file, one new distinct prompt per line')
    p.add_argument('--timeout',type=int,default=60)
    a=p.parse_args()
    url=urlsplit(a.base)
    if url.scheme!='http' or url.hostname not in {'localhost','127.0.0.1','::1'} or url.username or url.query or url.fragment:
        p.error('Point the probe at a local HTTP llama-server.')
    prompts=tuple(line for line in a.prompts.read_text().splitlines() if line.strip()) if a.prompts else PROMPTS
    if len(prompts)<3 or len(set(prompts))!=len(prompts) or not 3<=a.timeout<=3600:
        p.error('Use at least three distinct prompts and a valid timeout.')
    results=[]
    with httpx.Client(timeout=a.timeout,trust_env=False,follow_redirects=False) as client:
        for prompt in prompts:
            r=probe(client,a.base,prompt,a.timeout)
            results.append(r)
            print(json.dumps(r),flush=True)
    return 0 if all(r['met_chat_target'] for r in results) else 1


if __name__=='__main__':
    raise SystemExit(main())
