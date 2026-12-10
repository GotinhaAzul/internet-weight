"""Deterministic local API screen for English chat; open turns still require review."""
import argparse
import json
import random
import re
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler

DEFAULT_SEED=94817
HTTP=build_opener(ProxyHandler({}))

def criteria(seed):
    r=random.Random(seed)
    cities=r.sample(['Lima','Oslo','Accra','Bern','Paris','Quito','Seoul','Perth'],3)
    names=r.sample(['Asha','Mika','Tara','Nora','Leon','Juno','Omar','Vera'],3)
    a,b=r.randrange(11,31),r.randrange(32,53)
    cases=[
      ('arithmetic',f'What is {a} + {b}? Reply with only the number.',str(a+b),False),
      ('lookup',f'The passenger manifest lists {names[0]}: {cities[0]}, {names[1]}: {cities[1]}, and {names[2]}: {cities[2]}. Which city is {names[1]} traveling to? Reply with only the city name.',cities[1],False),
      ('followup',f'Correction: {names[1]} is now traveling to {cities[2]}. Which city is {names[0]} still traveling to? Reply with only the city name.',cities[0],True),
    ]
    for name,question,correct,wrong1,wrong2 in [
      ('durability','An API acknowledges background jobs with HTTP 202. The server might restart immediately afterward. Which action should it take BEFORE acknowledging?',
       'Commit the job to durable storage.','Add the job to a process-local queue.','Tell the client that the job has finished.'),
      ('idempotency','A payment provider has charged a card. A worker crashes before saving success locally. Which provider-side mechanism lets a retried request avoid a second charge?',
       'Reuse the original idempotency key.','Generate a fresh request identifier on every retry.','Only check whether a local success flag exists.'),
    ]:
        options=r.sample([correct,wrong1,wrong2],3)
        labels='ABC'
        prompt=question+'\n'+'\n'.join(f'{x}. {y}' for x,y in zip(labels,options))+'\nReply with only the letter of the correct option.'
        cases.append((name,prompt,labels[options.index(correct)],False))
    return cases

def matches(text,key):
    answer=re.sub(r'[.!]$','',text.strip()).strip()
    for mark in ('**','`'):
        if answer.startswith(mark) and answer.endswith(mark):
            answer=answer[len(mark):-len(mark)].strip()
    return answer.casefold()==key.casefold()

def check(base,model,seed=DEFAULT_SEED,timeout=60,opener=HTTP):
    u=urlsplit(base)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.username is not None or u.password is not None:
        raise ValueError('expected a local HTTP server')
    base=base.rstrip('/')
    with opener.open(base+'/v1/models',timeout=timeout) as r:
        names=[m.get('id') for m in json.load(r).get('data',[])]
    if model not in names:
        raise ValueError('model mismatch')
    history=[]
    results=[]
    for name,prompt,key,follow in criteria(seed):
        if not follow: history=[]
        history.append({'role':'user','content':prompt})
        body={'model':model,'messages':history,'temperature':0,'stream':False,'max_tokens':24,'seed':int(seed)%(2**31-1)}
        req=Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        start=monotonic()
        with opener.open(req,timeout=timeout) as r:
            payload=json.load(r)
        out=payload['choices'][0]['message']['content']
        if not isinstance(out,str):
            raise ValueError('missing assistant text')
        results.append(dict(case=name,messages=list(history),expected=key,response=out,correct=matches(out,key),seconds=monotonic()-start))
        history.append({'role':'assistant','content':out})
    score=sum(x['correct'] for x in results)
    return dict(test='english-functional-v1',model=model,seed=seed,passed=score==len(results),correct=score,total=len(results),cases=results)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True)
    p.add_argument('--model',default='gemma-4-26b-a4b-google-derived')
    p.add_argument('--seed',type=int,default=DEFAULT_SEED)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=check(a.url,a.model,a.seed)
    with a.output.open('x') as f:
        f.write(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return 0 if result['passed'] else 1

if __name__=='__main__':
    raise SystemExit(main())
