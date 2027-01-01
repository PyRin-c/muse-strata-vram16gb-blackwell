"""Run paired long retrieval and speculative decoding checks on the isolated Muse probe."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
from capture import BIN, ROOT, BUILD

sys.path.insert(0, str(ROOT / 'vendor/Strata/terminal/tools'))
from strata_tokenizer import Tokenizer

MODEL = ROOT / 'models/muse-glimmer-1.5-pyrin-custom-v9.gguf'
DRAFT = ROOT / 'models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
NAMES = ('s4', 'fp4', 'qres')
DEPTHS = (5, 25, 50, 75, 95)


def render(tok, instruction, question):
    # Same Muse format and direct-to-user prefix on both sides. No hidden reasoning budget.
    head = tok.encode('<|start|>system<|message|>Reasoning strength: 8.<|eot|>'
                      '<|start|>user<|message|>' + instruction + '\n', parse_special=True)
    tail = tok.encode('\n' + question + '<|eot|><|start|>assistant to=user<|message|>',
                      parse_special=True)
    return head, tail


def corpus(tok, n):
    sources = [ROOT/'README.md', ROOT/'README_en.md']
    for folder, patterns in [('engine/src/glimmer', ('.cu', '.cpp', '.hpp', '.cuh')),
                             ('terminal', ('.py',))]:
        folder = ROOT/'vendor/Strata'/folder
        sources.extend(sorted(p for p in folder.rglob('*') if p.suffix in patterns))
    ids = []
    for p in sources:
        ids.extend(tok.encode('\n\n' + p.name + '\n' + p.read_text(encoding='utf-8',errors='replace')))
        if len(ids) >= n:
            break
    return (ids * (1+n//len(ids)))[:n]


def retrieval(tok, body, n, seed):
    rng = random.Random(seed)
    names = ['Aster', 'Cobalt', 'Ginkgo', 'Marble', 'Violet']
    values = rng.sample(range(10000000,100000000), 25)
    order = names.copy()
    rng.shuffle(order)
    head, tail = render(tok, 'Read the engineering archive. Look up the station records in it.',
        'End of archive. What are the exact eight-digit reference numbers for stations '
        + ', '.join(order) + '? Output only these five lines in that order, one per station. '
        'Use the format StationName=XXXXXXXX with the correct number. No commentary.')
    ids = head + body[:n-len(head)-len(tail)] + tail
    truth = {}
    for i, (depth, name) in enumerate(zip(DEPTHS, names)):
        pos = n * depth // 100
        block = [(name,values[i])] + [(f'Annex-{4*i+j}',values[5+4*i+j]) for j in range(4)]
        rng.shuffle(block)
        note = '\n\nSTATION RECORDS\n' + ''.join(
            f'Station {key} has reference number {v}.\n' for key,v in block) + 'END RECORDS\n\n'
        note_ids = tok.encode(note)
        ids[pos:pos+len(note_ids)] = note_ids
        truth[name] = dict(depth=depth, code=str(values[i]), position=pos)
    if len(ids) != n:
        raise RuntimeError('bad retrieval length')
    return ids, truth


def score(answer, truth):
    # Count only an unambiguous association of the right key and the full number.
    result = {}
    for name, meta in truth.items():
        found = re.findall(r'(?i)\b'+name+r'\b[^\d\n]{0,25}(\d{8})\b',answer)
        result[name] = (found == [meta['code']])
    return result


def task_inputs(tok, body, n, chat):
    tasks = [
        ('python','参考資料を読んで最後の依頼に答えてください。',
         'Write a Python 3 LRU cache with type hints, O(1) operations, and five unittest tests. Provide the entire code.'),
        ('ja','以下は技術資料です。',
         '上記を参考に、ローカルで大規模言語モデルを動かす際に、メモリ消費を抑える設計と高速化の仕組みを日本語で詳しく説明してください。'),
        ('cpp','Read these reference materials.',
         'Write a complete C++20 program that benchmarks matrix multiplication on one CPU. Include a correctness check and timing.'),
        ('story','以下を資料として読み、末尾の指示に従ってください。',
         'この技術を研究している主人公が東京駅から寝台列車に乗り込む場面から始まる短編小説を、情景描写と会話を交え日本語で1200字程度書いてください。')]
    if chat:
        sys.path.insert(0, str(ROOT/'vendor/Strata/terminal'))
        from serve.frontend import ChatTemplate
        template = ChatTemplate(ROOT/'build/strata_tokenizer/chat_template.jinja')
    for i,(key,inst,question) in enumerate(tasks):
        if chat:
            # Keep the token count fixed while using Muse's full system and turn format.
            user = inst+'\n<reference>\nINSERT_BODY_HERE\n</reference>\n\n'+question
            text = template.render([dict(role='user',content=user)],
                                   add_generation_prompt=True,reasoning_effort='low')
            h,t = [tok.encode(s,parse_special=True) for s in text.split('INSERT_BODY_HERE')]
        else:
            h,t = render(tok,inst,question)
        off = i*n
        yield key, h + body[off:off+n-len(h)-len(t)] + t, {}

def main(args):
    dest = BUILD / args.label
    chunk = 512 if args.kv == 'nvfp4_v2' else 1024
    ctx = args.ctx
    n = args.tokens or (ctx-chunk)
    if n%chunk or n<4096 or n+args.gen+16>ctx or not args.label or Path(args.label).name != args.label:
        raise ValueError('use aligned inputs with space for decoding, and a new output label')
    if len(set(args.modes)) != len(args.modes) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('duplicate modes or seeds')
    dest.mkdir(exist_ok=False)
    tok = Tokenizer.from_gguf(str(MODEL))
    body = corpus(tok, n*(4 if args.tasks else 1))
    cases = list(task_inputs(tok,body,n,args.chat)) if args.tasks else [
        (f'lookup{s}', *retrieval(tok,body,n,s)) for s in args.seeds]
    modes = args.modes
    jobs = []
    metadata = {}
    for mode in modes:
        jobs.append(dict(id=f'warm_{mode}', prompt_ids=body[:4096], gen=32, tf=0, nvfp4_case=mode))
    for i,(case,prompt,truth) in enumerate(cases):
        if len(prompt)!=n:
            raise ValueError(case)
        for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
            jid = f'{case}_{mode}'
            metadata[jid] = dict(case=case, method=NAMES[mode], truth=truth)
            jobs.append(dict(id=jid,prompt_ids=prompt,gen=args.gen,tf=0,temperature=0.,seed=42,nvfp4_case=mode))
    (dest/'metadata.json').write_text(json.dumps(dict(options=vars(args),jobs=metadata),indent=2))
    with (dest/'jobs.jsonl').open('w') as file:
        for j in jobs:
            file.write(json.dumps(j,separators=(',',':'))+'\n')
    env = {k:v for k,v in os.environ.items() if not k.startswith(('NVFP4_', 'GLIMMER_'))}
    env.update(GLIMMER_S1_LUT='1',GLIMMER_S2_PAIR='1',GLIMMER_S4_GLOBAL='1',
               GLIMMER_DISABLE_IQ_REPACK='1',GLIMMER_M1_POOL='1',GLIMMER_NVFP4_ATTN='0')
    cmd = [BIN/'Release/strata-glimmer.exe','--model',MODEL,'--ctx',str(ctx),'--kv',args.kv,
           '--kv-swa','q8_0','--elastic',str(args.elastic),'--kv-init','65536',
           '--prefill-chunk',str(chunk),'--cpu-ffn','0',
           '--suffix',str(args.suffix),'--jobs','jobs.jsonl','--jobs-out','.']
    if args.draft:
        cmd.extend(['--draft',DRAFT,'--host-selector','1','--draft-tree','pastree'])
    print(f'{dest.name} ctx={ctx} prompt={n} draft={args.draft} kv={args.kv} jobs={len(jobs)}',flush=True)
    start = time.monotonic()
    with (dest/'engine.log').open('wb') as log:
        subprocess.run(cmd,cwd=dest,env=env,stdout=log,stderr=log,check=True)
    print('elapsed',round(time.monotonic()-start,2),flush=True)
    summarize(dest, tok)


def summarize(dest, tok):
    meta = json.loads((dest/'metadata.json').read_text())
    opt = meta['options']
    chunk = 512 if opt['kv']=='nvfp4_v2' else 1024
    n = opt['tokens'] or opt['ctx']-chunk
    log = (dest/'engine.log').read_text(errors='replace')
    if 'failed=0 nan=0' not in log or (opt['draft'] and '[pastree] active:' not in log):
        raise RuntimeError('missing jobs or PASTree status')
    counters = re.findall(r'\[native\] mode=(\d+) calls=(\d+)',log)
    if len(counters) != len(meta['jobs'])+len(opt['modes']):
        raise RuntimeError('missing dispatch counts')
    if opt['tasks']:
        with (dest/'jobs.jsonl').open() as inp:
            prompts={j['id']: j['prompt_ids'] for j in map(json.loads,inp)}
    items=[]
    for (jid,props),(mode,count) in zip(meta['jobs'].items(),counters[len(opt['modes']):],strict=True):
        obj=json.loads((dest/(jid+'.gen.json')).read_text())
        expected = 12*((n-1024)//chunk)+1 if int(mode) else 0
        if int(count)!=expected or NAMES[int(mode)]!=props['method']:
            raise RuntimeError((jid,mode,count,expected))
        if obj['nan'] or obj['pp_tok_s']<=0 or not obj['gen_ids']:
            raise RuntimeError(jid)
        if opt['draft'] and not obj['tree_rounds']:
            raise RuntimeError('DFlash tree was not exercised')
        generated_ids=obj['gen_ids']
        answer=tok.decode(generated_ids).split('<|eot|>')[0]
        if opt.get('chat'):
            delimiter='to=user<|message|>'
            answer=answer.split(delimiter,1)[1] if delimiter in answer else ''
        # A high match to the input can inflate apparent speculative speed.
        # Do not use this diagnostic to exclude any measured jobs.
        copied=None
        if opt['tasks']:
            ids=prompts[jid]
            source=set(tuple(ids[k:k+16]) for k in range(len(ids)-15))
            grams=[tuple(generated_ids[k:k+16]) for k in range(len(generated_ids)-15)]
            copied=sum(g in source for g in grams)/max(1,len(grams))
        offers=obj['drafts_offered']-obj['suffix_offered']
        accepted=obj['drafts_accepted']-obj['suffix_accepted']
        if not 0<=accepted<=offers or (opt['draft'] and not offers):
            raise RuntimeError('bad draft statistics')
        row=dict(case=props['case'],method=props['method'],n=n,calls=int(count),
            pp_s=n/obj['pp_tok_s'],pp=obj['pp_tok_s'],decode=obj['decode_tok_s'],
            generated=len(obj['gen_ids']),accepted=accepted,offered=offers,tree=obj['tree_rounds'],
            rounds=obj['rounds'],suffix_accepted=obj['suffix_accepted'],suffix_offered=obj['suffix_offered'],
            match=score(answer,props['truth']),answer=answer if props['truth'] else None,
            input_overlap_16=copied, reply_started=bool(answer))
        print(json.dumps(row,ensure_ascii=True),flush=True)
        items.append(row)
    aggregates={}
    for mode in opt['modes']:
        rows=[o for o in items if o['method']==NAMES[mode]]
        s=lambda key:sum(o[key] for o in rows)
        aggregates[NAMES[mode]]=dict(pp_median=statistics.median(o['pp'] for o in rows),
            correct=sum(sum(o['match'].values()) for o in rows),total=sum(len(o['match']) for o in rows),
            accepted=s('accepted'),offered=s('offered'),rate=s('accepted')/s('offered') if s('offered') else None,
            decode_median=statistics.median(o['decode'] for o in rows),generated=s('generated'),
            rounds=s('rounds'),tree=s('tree'),suffix_offered=s('suffix_offered'))
    (dest/'results.json').write_text(json.dumps(dict(aggregate=aggregates,rows=items),indent=2))
    print(json.dumps(aggregates,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True)
    p.add_argument('--ctx',type=int,default=524288)
    p.add_argument('--kv',choices=['nvfp4','nvfp4_v2'],default='nvfp4')
    p.add_argument('--tokens',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=[514])
    p.add_argument('--modes',type=int,nargs='+',choices=[0,1,2],default=[0,1,2])
    p.add_argument('--gen',type=int,default=192)
    p.add_argument('--suffix',type=int,choices=[0,1],default=0)
    p.add_argument('--elastic',type=int,choices=[0,1],default=0)
    p.add_argument('--draft',action='store_true')
    p.add_argument('--tasks',action='store_true')
    p.add_argument('--chat',action='store_true',help='use the full Muse chat template on generation tasks')
    args=p.parse_args()
    if args.chat and not args.tasks:
        p.error('--chat requires --tasks')
    main(args)
