"""Live Windows smoke test for the normal Muse launcher and its SSD prefix cache."""
import argparse
import contextlib
import hashlib
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from long_ab import BUILD, MODEL, ROOT, Tokenizer, corpus, retrieval, score

LIMIT = 131072  # Former policy boundary, now only a regression test case.
SHORT = 8192
CONFIG = ROOT / "build/strata_serve_cfg.json"
ENGINE_LOG = ROOT / "build/logs/strata_serve.log"


def exact_prompt(tok, limit, seed):
    ids, truth = retrieval(tok, corpus(tok, limit), limit, seed)
    prompt = tok.decode(ids)
    left, sep, right = prompt.rpartition("End of archive.")
    assert sep
    # Leave a small padding budget to compensate for BPE joins on round-trip.
    head = tok.decode(tok.encode(left, parse_special=True)[:-128]) + "\n"
    tail = "\n"+sep+right
    def length(s):
        return len(tok.encode(s, parse_special=True))
    n = limit-1-length(head+tail)
    assert 0 < n < 4096, n
    for _ in range(4):
        s = head + " field"*n + tail
        adjust = limit-1-length(s)
        if not adjust:
            assert length(s+"Station")==limit
            for key, meta in truth.items():
                assert f"Station {key} has reference number {meta['code']}." in s
            return s, truth
        n += adjust
    raise RuntimeError("could not synthesize boundary prompt")


def run(dest, label, preset, prompt, truth, limit, original, short, disabled=False,
        chat=False, chat_only=False, chat_budget=1024):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path, body=None, timeout=210):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base+path, data, headers={
            'Content-Type':'application/json','Origin':base, 'Referer':base+'/'})
        try:
            with opener.open(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            raise RuntimeError((path,e.code,e.read()[:500])) from e

    cache_dir = dest / ('cache' + preset)
    args = ['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',
            str(ROOT/f'serve_{preset}.ps1'),'-Port',str(port),'-DiskCacheDir',str(cache_dir)]
    if disabled:
        args.append('-NoNvfp4Attn')
    env = {k:v for k,v in os.environ.items() if not k.startswith('GLIMMER_')}
    print('launch',label,port,flush=True)
    offset = ENGINE_LOG.stat().st_size if ENGINE_LOG.exists() else 0
    def log():
        if not ENGINE_LOG.exists():
            return ''
        with ENGINE_LOG.open('rb') as inp:
            inp.seek(offset)
            return inp.read().decode('utf-8',errors='replace')
    ready=False
    saved_config=None
    with (dest/(label+'.log')).open('wb') as output:
        process = subprocess.Popen(args,cwd=ROOT,env=env,stdout=output,stderr=output,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(180):
                if process.poll() is not None:
                    raise RuntimeError(f'{label} exited at startup')
                try:
                    request('/health',timeout=3)
                    ready=True
                    break
                except (OSError,urllib.error.URLError):
                    time.sleep(1)
            if not ready:
                raise TimeoutError(label)
            launch_config=CONFIG.read_bytes()
            c=json.loads(launch_config.decode('utf-8-sig'))
            assert c['port']==port and Path(c['exe']).resolve()==ROOT/'build/strata/Release/strata-glimmer.exe'
            flags=c['args']
            assert str(cache_dir) in flags
            saved_config=launch_config
            assert all(x in flags for x in ('--mmproj','--draft','--disk-cache-dir','pastree'))
            assert flags[flags.index('--suffix')+1]=='1'
            print('ready',label,flush=True)
            def complete(name,s,max_tokens=48,expected=None):
                is_chat = name.startswith('chat_')
                body = dict(model=c['model_name'], temperature=0, max_tokens=max_tokens,
                            seed=42, stream=False)
                if is_chat:
                    body['messages'] = [dict(role='user', content=s)]
                    if name=='chat_tool':
                        body['tools'] = [dict(type='function', function=dict(
                            name='lookup_station', description='Look up a station by name.',
                            parameters=dict(type='object',properties={'name':dict(type='string')},
                                            required=['name'])))]
                        body['tool_choice']='required'
                else:
                    body['prompt'] = s
                path = '/v1/chat/completions' if is_chat else '/v1/completions'
                start = time.monotonic()
                old=len(log())
                result = request(path,body,timeout=3600)
                delta=log()[old:]
                choice = result['choices'][0]
                answer = (choice['message'].get('content') or '') if is_chat else choice['text']
                record=dict(name=name,seconds=round(time.monotonic()-start,3),
                     usage=result['usage'],text=answer,finish_reason=choice.get('finish_reason'),
                     prompt_sha256=hashlib.sha256(s.encode()).hexdigest(),
                     events=[l for l in delta.splitlines() if any(x in l for x in
                           ('[nvfp4-attn]', 'disk-cache:', '[pastree]', 'ready: arch=', 'mmproj loaded'))])
                if expected is not None:
                    record['matches']=sum(score(record['text'],expected).values())
                elif name in ('below','boundary','full','live','restored','back_below','chat_long'):
                    record['matches']=sum(score(record['text'],truth).values())
                if name=='chat_tool':
                    # Only inspect the emitted request. There is no actual tool or external call.
                    record['tool_calls'] = choice['message'].get('tool_calls', [])
                print(json.dumps(record,ensure_ascii=True),flush=True)
                with (dest/(label+'.jsonl')).open('a',encoding='utf-8') as db:
                    db.write(json.dumps(record)+'\n')
                if disabled:
                    assert '[nvfp4-attn]' not in delta and 'glmkv_fp4_' not in delta
                    if name in ('short','boundary'):
                        assert 'disk-cache: restored' not in delta
                else:
                    m=re.search(r'\[nvfp4-attn\] prompt=(\d+) cached=(\d+) policy=(\w+) calls=(\d+)', delta)
                    assert m, record
                    n, cached, calls = (int(m[i]) for i in (1,2,4))
                    assert n==record['usage']['prompt_tokens']
                    assert m[3]=='native', record
                    if name=='short':
                        assert n==SHORT and cached==0 and calls>0
                    elif name=='short_restored':
                        assert n==SHORT and cached==n-1 and calls==0 and 'from glmkv_fp4_' in delta
                    elif name=='boundary' and preset=='512k':
                        assert n==LIMIT and cached==LIMIT-1 and calls==0, record
                    elif name in ('boundary','full'):
                        assert n==limit and cached==0 and calls>0
                    elif name in ('restored','live','return_long'):
                        assert n==limit and cached==n-1 and calls==0
                        if name in ('restored','return_long'):
                            assert 'from glmkv_fp4_' in delta
                    elif name=='below':
                        assert n==LIMIT-1 and cached==0 and calls>0
                    elif name=='back_below':
                        assert n==LIMIT-1 and cached==n-1 and calls==0
                        assert 'from glmkv_fp4_' in delta
                    elif name=='unaligned':
                        assert cached%1024!=0 and calls>0
                    elif name=='chat_long':
                        assert n>=LIMIT and calls>0
                    elif name in ('chat_medium','chat_ja','chat_code','chat_tool'):
                        assert 1024<n<LIMIT and calls>0
                    elif name=='chat_short':
                        assert n<LIMIT and calls==0
                return record

            if limit==LIMIT:
                brief,keys=short
            if not chat_only:
                long=prompt+'Station'
                if limit==LIMIT:
                    short_result=complete('short',brief+'Station',expected=keys)
                    assert short_result['usage']['prompt_tokens']==SHORT
                if limit==LIMIT and preset=='512k' and not disabled:
                    complete('below',prompt)
                first=complete('boundary' if limit==LIMIT else 'full',long)
                assert first['usage']['prompt_tokens']==limit
                if not disabled:
                    live=complete('live',long)
                    request('/v1/unload?wait=1',{})
                    request('/v1/load',{})
                    restored=complete('restored',long)
                    assert first['text']==live['text']==restored['text']
                    if limit==LIMIT:
                        result=complete('short_restored',brief+'Station',expected=keys)
                        assert result['text']==short_result['text']
                    if limit==LIMIT and preset=='512k':
                        complete('return_long',long)
                        complete('prime_odd',long+' record'*7,8)
                        complete('unaligned',long+' record'*7+' code'*3072,12)
                        complete('back_below',prompt)
                        if chat:
                            content = prompt[prompt.index('Read the engineering archive.'):].rsplit('<|eot|>',1)[0]
                            complete('chat_long',content,chat_budget)
            if chat and limit==LIMIT and preset=='512k':
                content = brief[brief.index('Read the engineering archive.'):].rsplit('<|eot|>',1)[0]
                complete('chat_medium',content,chat_budget,expected=keys)
                complete('chat_short','Return the answer to 17 + 26 in digits only.',256)
                archive=content.split('\n',1)[1].rsplit('End of archive.',1)[0]
                tasks = {
                    'chat_ja': '記録を読んで、Aster と Violet の照会番号をそれぞれ駅名とともに日本語の一文で報告してください。',
                    'chat_code': 'What does Python print? Answer with the exact printed value only.\n'
                                 'a = [1, 2, 3, 4, 5]\nprint(sum(x*x for x in a if x % 2))',
                    'chat_tool': 'Call lookup_station exactly once for station Ginkgo.',
                }
                for name,question in tasks.items():
                    complete(name,name+'\n<reference>\n'+archive+'\n</reference>\n'+question,chat_budget)
            assert '[pastree] active:' in log()
            assert 'mmproj loaded on CPU' in log()
            assert 'res=13/13,host_mib=0.0' in log()
            if not disabled:
                assert '[nvfp4-attn] auto ready=1' in log() and 'min_prompt=' not in log()
        finally:
            if ready:
                with contextlib.suppress(Exception):
                    request('/v1/unload?wait=1',{},30)
            if process.poll() is None:
                subprocess.run(['taskkill.exe','/PID',str(process.pid),'/T','/F'],
                               stdout=subprocess.DEVNULL,check=False)
                process.wait(timeout=20)
            (dest/(label+'-engine.log')).write_bytes(log().encode())
            # Restore only the file produced by this run, including on startup failures.
            current = CONFIG.read_bytes() if CONFIG.exists() else None
            if current and saved_config is None:
                with contextlib.suppress(ValueError):
                    cfg = json.loads(current.decode('utf-8-sig'))
                    if cfg.get('port') == port and str(cache_dir) in cfg.get('args', []):
                        saved_config = current
            if current and current==saved_config:
                if original is not None:
                    CONFIG.write_bytes(original)
                else:
                    CONFIG.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--label',required=True)
    parser.add_argument('--runs',nargs='+',choices=['512k','1m','off','1m-off'])
    parser.add_argument('--full',action='store_true',help='use the preset context minus one prefill chunk')
    parser.add_argument('--chat',action='store_true',help='also check long and short 512K chat requests')
    parser.add_argument('--chat-only',action='store_true',help='run only the short chat comparison on 512K')
    parser.add_argument('--chat-budget',type=int,default=1024,help='output limit for archive chat questions')
    opt=parser.parse_args()
    if opt.chat_only:
        opt.chat=True
        opt.runs=opt.runs or ['off','512k']
        if opt.full or set(opt.runs)-{'512k','off'}:
            parser.error('--chat-only supports 512k and off')

    if Path(opt.label).name!=opt.label or opt.label in ('','.','..'):
        parser.error('use a new run name')
    dest=BUILD/opt.label
    dest.mkdir(parents=True,exist_ok=False)
    original=CONFIG.read_bytes() if CONFIG.exists() else None
    if original:
        (dest/'original-config.json').write_bytes(original)
    tok=Tokenizer.from_gguf(str(MODEL))
    short=exact_prompt(tok,SHORT,290) if not opt.full else None
    for label in opt.runs or (['512k','1m'] if opt.full else ['512k','off','1m']):
        preset='1m' if label.startswith('1m') else '512k'
        limit,seed=(1048064,1811) if preset=='1m' else (523264,821)
        if not opt.full:
            limit,seed=LIMIT,103
        prompt,truth=short if opt.chat_only else exact_prompt(tok,limit,seed)
        (dest/(label+'-truth.json')).write_text(json.dumps(truth,indent=2))
        run(dest,label,preset,prompt,truth,limit,original,short,label.endswith('off'),
            opt.chat,opt.chat_only,opt.chat_budget)
