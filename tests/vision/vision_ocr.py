"""Replay precomputed V5 vision features through the actual quantized language model.

The prompt uses only the question. Each request starts at position 0.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import re
import subprocess
import sys
import tempfile
import time

import jinja2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'vendor/Strata/terminal/tools'))
from strata_tokenizer import Tokenizer

MODEL = 'muse-glimmer-1.5-pyrin-custom-v5.gguf'
MMPROJ = 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf'
PROMPT = ('Transcribe all 12 codes in this image exactly as printed. '
          'Read from left to right, then top to bottom. Output 4 lines with 3 codes '
          'per line, separated by single spaces. Keep any leading zeros. Output only the codes.')


FORM_PROMPT = "In the inspection panel labeled 検査区画 08 (the center panel if multiple panels are shown), transcribe the 製品番号 product code column for rows 01 to 15 from top to bottom. Output only the 15 codes, one per line. Keep all letters, hyphens and digits exactly as printed. Do not include row numbers."


def token_segments(tokenizer, template, question):
    src = re.sub(r'{%-?\s*(?:end)?generation\s*-?%}', '', template.read_text(encoding='utf8'))
    content = [dict(type='image'), dict(type='text', text=question)]
    prompt = jinja2.Environment().from_string(src).render(
        messages=[dict(role='user', content=content)], bos_token=tokenizer.decode([200000]),
        reasoning_effort='low', add_generation_prompt=True)
    # Force the direct answer recipient to keep OCR deterministic.
    prompt += ' to=user<|message|>'
    a, b = prompt.split('<|patch|>')
    prefix, suffix = (tokenizer.encode(x, parse_special=True) for x in (a, b))
    if prefix + [200092] + suffix != tokenizer.encode(prompt, parse_special=True):
        raise ValueError('Tokenizer or image placeholder mismatch')
    return prefix, suffix


def bf16_round(src, dst):
    """Same round-to-nearest-even as the engine's ordinary image-cache path."""
    n, rem = divmod(src.stat().st_size, 6656 * 4)
    if not n or rem:
        raise ValueError(src)
    data = np.memmap(src, dtype='<u4', mode='r')
    with dst.open('wb') as out:
        for i in range(0, len(data), 1 << 20):
            u = data[i:i+(1 << 20)]
            if not np.isfinite(u.view('<f4')).all():
                raise ValueError('Non-finite input')
            ((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000).tofile(out)
    return n


def read_until(proc, marker, ids=None):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f'engine exited, status={proc.poll()}')
        line = line.strip()
        if line.startswith('ERR'):
            raise RuntimeError(line)
        if line.startswith(marker):
            return line
        if ids is not None and line.startswith('T '):
            ids.append(int(line.split()[1]))


def send(proc, command):
    proc.stdin.write(command + '\n')
    proc.stdin.flush()


def generate(args):
    model = args.models / MODEL
    tok = Tokenizer.from_gguf(model)
    questions = {}
    if args.questions:
        cases = json.loads(args.questions.read_text(encoding='utf8'))
        questions = {case['id']:case['question'] for case in cases}
        if args.by_panel or args.form or args.native_profile or len(questions) != len(cases):
            raise ValueError('Use unique case ids with precomputed features')
    prefix, suffix = token_segments(tok, args.template, args.prompt)
    csv = lambda ids: ','.join(map(str, ids))
    cmd = [str(args.exe.resolve()), '--serve', '--model', str(model.resolve()),
           '--mmproj', str((args.models / MMPROJ).resolve()), '--vision-mode', 'cpu',
           '--ctx', '16384', '--kv', 'nvfp4', '--kv-swa', 'q8_0',
           '--prefill-chunk', '512', '--cpu-ffn', '0', '--suffix', '0']
    logdir = args.out.resolve().parent
    logdir.mkdir(exist_ok=True, parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('GLIMMER_')}
    if args.native_profile:
        env['GLIMMER_VISION_PROFILE'] = args.native_profile
    with args.out.open('x', encoding='utf8') as output, args.out.with_suffix('.log').open('w') as log, \
            tempfile.TemporaryDirectory(dir=logdir) as tmp:
        tmp = Path(tmp)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                encoding='utf8', cwd=tmp, env=env)
        try:
            print(read_until(proc, 'READY '), flush=True)
            for i, file in enumerate(args.inputs, 1):
                question = args.prompt
                if questions:
                    question = questions[file.stem.split('_', 1)[1]]
                    prefix, suffix = token_segments(tok, args.template, question)
                if args.by_panel:
                    question = FORM_PROMPT.replace('08 (the center panel if multiple panels are shown)', f'{i:02}')
                    prefix, suffix = token_segments(tok, args.template, question)
                if args.native_profile:
                    # Reference check: single GEN with the model's own CPU image encoder.
                    shutil.copyfile(file, tmp/'image.png')
                    n = None
                    start = end_image = time.perf_counter()
                    send(proc, 'GEN 160 temperature=0 top_k=1 cache_prompt=0 image=image.png ' +
                         csv(prefix + [200092] + suffix))
                else:
                    n = bf16_round(file, tmp/'image.f32')
                    if n + len(prefix) + len(suffix) + 160 > 16384:
                        raise ValueError('Vision sequence too long')
                    start = time.perf_counter()
                    send(proc, 'PREFILL 0 ' + csv(prefix))
                    if read_until(proc, 'PREFILL_OK ') != f'PREFILL_OK {len(prefix)}':
                        raise RuntimeError('prefix mismatch')
                    send(proc, f'IMG {len(prefix)} {n} image.f32')
                    if read_until(proc, 'IMG_OK ') != f'IMG_OK {n}':
                        raise RuntimeError('image length mismatch')
                    end_image = time.perf_counter()
                    send(proc, f'GEN 160 temperature=0 top_k=1 cache_prompt=0 pos0={len(prefix)+n} ' + csv(suffix))
                ids = []
                done = read_until(proc, 'DONE', ids)
                elapsed = time.perf_counter() - start
                text = tok.decode(ids)
                text = re.sub(r'(<\|eot\|>|<\|end_of_text\|>|<\|eom\|>)+$', '', text).strip()
                record = dict(input=f'panel_{i:02}' if args.by_panel else file.stem, prompt=question, image_tokens=n, prediction=text,
                              generation_ids=ids, status=done, ingest_s=None if args.native_profile else end_image-start, lm_s=elapsed)
                output.write(json.dumps(record, ensure_ascii=False) + '\n')
                output.flush()
                print(f'{file.stem}: {elapsed:.2f}s ({end_image-start:.2f}s ingest) {text!r}', flush=True)
        finally:
            if proc.poll() is None:
                send(proc, 'QUIT')
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, default=ROOT/'models')
    p.add_argument('--exe', type=Path, default=ROOT/'build/strata/Release/strata-glimmer.exe')
    p.add_argument('--template', type=Path, default=ROOT/'build/strata_tokenizer/chat_template.jinja')
    p.add_argument('--by-panel', action='store_true', help='Request panel 01, 02, ... once per input in order')
    p.add_argument('--form', action='store_true', help='Read the 15 product codes in section 08')
    p.add_argument('--native-profile', help='Use PNG inputs and the built-in CPU image encoder')
    p.add_argument('--prompt', default=PROMPT)
    p.add_argument('--questions', type=Path, help='Use a JSON question set for method_caseID.f32 inputs')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('inputs', type=Path, nargs='+')
    args = p.parse_args()
    if args.form:
        args.prompt = FORM_PROMPT
    generate(args)
