"""Evaluate V5 region OCR through the local Strata OpenAI endpoint."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import time
from urllib import request, error

from score_vision_ocr import grade


def ask(port, file, question, option=None, tokens=240):
    fmt = 'jpeg' if file.suffix.lower() in ('.jpg', '.jpeg') else 'png'
    source = f'data:image/{fmt};base64,' + base64.b64encode(file.read_bytes()).decode('ascii')
    body = dict(model='muse-glimmer-1.5-pyrin-custom-v5', stream=False, temperature=0,
                top_k=1, reasoning_effort='low', reasoning_budget_tokens=32, max_tokens=tokens, cache_prompt=False,
                messages=[dict(role='user', content=[
                    dict(type='image_url', image_url=dict(url=source)),
                    dict(type='text', text=question)])])
    if option is not None:
        body['vision_regions'] = option
    req = request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                          headers={'Content-Type':'application/json'})
    start = time.perf_counter()
    try:
        with request.urlopen(req, timeout=1800) as f:
            answer = json.load(f)
    except error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {e.read().decode()[:500]}') from e
    elapsed = time.perf_counter() - start
    first = answer['choices'][0]
    return dict(seconds=elapsed, prediction=first['message']['content'],
                finish=first['finish_reason'], usage=answer['usage'],
                regions=answer.get('vision_regions'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18567)
    parser.add_argument('--only', nargs='+')
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument('--first', action='store_true', help='For queries requesting NONE where the field is absent')
    policy.add_argument('--counted', action='store_true', help='Require the output shape specified in the question')
    policy.add_argument('--refine', action='store_true', help='Use V5 to select a region on a spatial or dense overview')
    parser.add_argument('--max-regions', type=int, help='Limit region reads after selection')
    args = parser.parse_args()
    if args.max_regions is not None and not args.refine:
        parser.error('--max-regions requires --refine')
    if args.max_regions is not None and not 1 <= args.max_regions <= 24:
        parser.error('--max-regions must be between 1 and 24')
    cases = json.loads(args.cases.read_text(encoding='utf8'))
    with args.out.open('x', encoding='utf8') as output:
        for case in cases:
            if args.only and case['id'] not in args.only:
                continue
            path = args.cases.parent/case['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
                raise ValueError(f'Input has changed: {path}')
            point = case.get('point')
            region = ('point', {'point': point}) if point is not None else ('auto', 'auto')
            methods = [('whole', None), region]
            if case['group'] == 'grid':
                methods = [('auto', 'auto')]
            if args.first or args.counted or args.refine:
                if case['group'] != 'blind' or 'NONE' not in case['question']:
                    raise ValueError('region matching needs a blind question with an explicit NONE instruction')
                options = {'stop_after_match': True}
                if args.counted or args.refine:
                    options.update(case['requested_shape'])
                if args.refine:
                    options['refine'] = True
                    if args.max_regions is not None:
                        options['max_regions'] = args.max_regions
                methods = [('refine' if args.refine else 'counted' if args.counted else 'first', options)]
            for method, opt in methods:
                blind = case['group'] == 'blind'
                tokens = 4096 if case['group'] == 'grid' else (6144 if blind and opt else 384)
                answer = ask(args.port, path, case['question'], opt, tokens=tokens)
                metrics = grade(case['expected'], answer['prediction'], case['fmt'], blind=blind)
                row = dict(**case, method=method, **answer, **metrics)
                print(case['id'], method, metrics['exact'], '/', metrics['fields'],
                      f"{answer['seconds']:.2f}s", answer['finish'], flush=True)
                output.write(json.dumps(row, ensure_ascii=False)+'\n')
                output.flush()


if __name__ == '__main__':
    main()
