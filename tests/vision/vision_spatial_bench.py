"""Measure V5 4K dense vs spatial attention. No auxiliary recognizer or service."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from vision_ocr import HERE, ROOT, MODEL, MMPROJ
from score_vision_ocr import grade

PROFILES = {'s': '4k-spatial', 'd': '4k'}
TERMINAL = ROOT/'vendor/Strata/terminal'


def encode_replay(args, cases):
    probe = args.bin/'glimmer_vision_probe.exe'
    small = ROOT/'vendor/Strata/app/desktop/src-tauri/icons/ios/AppIcon-20x20@1x.png'
    out = args.out
    for tag in ('sa', 'da', 'db', 'sb'):
        selected = cases[:3] if tag[1] == 'a' else cases[3:]
        cmd = [probe, args.models/MMPROJ, 'resident', small, '-']
        for q in selected:
            cmd += [args.cases.parent/q['file'], out/(tag[0]+'_'+q['id']+'.f32')]
        env = dict(os.environ, NCXV_THREADS='24', GLIMMER_VISION_GPU_FAST='1',
                   GLIMMER_VISION_PROFILE=PROFILES[tag[0]])
        with (out/(tag+'.out')).open('xb') as timing, (out/(tag+'.log')).open('xb') as log:
            subprocess.run(cmd, stdout=timing, stderr=log, env=env, check=True)
    inputs = [out/(p+'_'+case['id']+'.f32') for i, case in enumerate(cases)
              for p in ('ds' if i % 2 else 'sd')]
    subprocess.run([sys.executable, '-B', HERE/'vision_ocr.py', '--models', args.models,
                    '--exe', args.bin/'strata-glimmer.exe', '--template', args.tokenizer/'chat_template.jinja',
                    '--questions', args.cases, '--out', out/'full.jsonl', *inputs],
                   env=dict(os.environ, NCXV_THREADS='24', PYTHONUTF8='1'), check=True)


def refine(args, tag):
    out = args.out/('refine-'+tag)
    out.mkdir(exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', args.port))
    mm = args.models/MMPROJ
    config = dict(exe=str(args.bin/'strata-glimmer.exe'),
                  args=['--model', str(args.models/MODEL), '--mmproj', str(mm), '--vision-mode', 'gpu',
                        '--ctx', '16384', '--kv', 'nvfp4', '--kv-swa', 'q8_0', '--prefill-chunk', '512',
                        '--image-cache-mib', '96', '--cpu-ffn', '0', '--suffix', '0'],
                  cwd=str(TERMINAL), tokenizer=str(args.tokenizer), model_name=Path(MODEL).stem,
                  arch='muse-glimmer', family='glimmer', port=args.port, host='127.0.0.1',
                  log=str(out/'engine.log'), reasoning_effort='low',
                  sampling=dict(temperature=0., top_p=1., top_k=1), any_model=True, open_browser=False,
                  glimmer_mmproj=str(mm), glimmer_vision_device='gpu')
    cfg = out/'config.json'
    cfg.write_text(json.dumps(config), encoding='utf8')
    env = dict(os.environ, PYTHONUTF8='1', PYTHONPATH=str(TERMINAL), GLIMMER_VISION_PROFILE=PROFILES[tag],
               GLIMMER_VISION_GPU_FAST='1', NCXV_THREADS='24', PYTHONDONTWRITEBYTECODE='1')
    env.pop('GLIMMER_VISION_GPU_RESIDENT', None)
    log = out/'server.log'
    print('Starting', PROFILES[tag], flush=True)
    with log.open('wb') as output:
        proc = subprocess.Popen([sys.executable, '-u', '-m', 'serve.server', '--engine', 'strata',
                                 '--config', str(cfg), '--host', '127.0.0.1', '--port', str(args.port)],
                                cwd=TERMINAL, env=env, stdout=output, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            deadline = time.monotonic() + 240
            while b'ready: http' not in log.read_bytes():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'Check server startup in {log}')
                time.sleep(.5)
            subprocess.run([sys.executable, '-B', HERE/'vision_regions_http.py',
                            '--cases', args.cases, '--port', str(args.port), '--refine',
                            '--max-regions', '3', '--out', out/'http.jsonl'], check=True, env=env)
        finally:
            if proc.poll() is None:
                try:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                    proc.wait(timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    proc.terminate()
                    proc.wait()


def log_text(path):
    raw = path.read_bytes()
    return raw.decode('utf16' if raw.startswith(b'\xff\xfe') else 'utf8')


def verify_refinement(out, tag, cases):
    results = [json.loads(line) for line in (out/'http.jsonl').read_text(encoding='utf8').splitlines()]
    log = log_text(out/'engine.log')
    if len(results) != len(cases) or f'profile={PROFILES[tag]},' not in log:
        raise ValueError('Incomplete or unexpected server profile')
    grids = [int(line.split('tokens=')[1].split()[0]) for line in log.splitlines()
             if 'vision_gpu (stream-2slot)' in line]
    for case, result in zip(cases, results):
        regions = result['regions']
        overview = (regions or {}).get('overview', {})
        if (case['id'] != result['id'] or overview.get('profile') != PROFILES[tag] or
                not grids or grids[0] <= 1024):
            raise ValueError('Overview must exercise the requested high-resolution profile')
        count = 1 + len(regions['parts'])
        if len(grids) < count:
            raise ValueError('Missing encoder call')
        grids = grids[count:]
    if grids:
        raise ValueError('Unexpected encoder calls')


def score(out, cases):
    timings = {}
    for tag in ('sa', 'da', 'db', 'sb'):
        if f'profile={PROFILES[tag[0]]},' not in log_text(out/(tag+'.log')):
            raise ValueError('Unexpected encoder profile')
        lines = log_text(out/(tag+'.out')).splitlines()
        if len(lines) != 4:
            raise ValueError('Expected a warmup and three encodes')
        for q, line in zip(cases[:3] if tag[1] == 'a' else cases[3:], lines[1:]):
            parts = dict(item.split('=') for item in line.split())
            if parts['grid'] != '137x77' or parts['tokens'] != '10549':
                raise ValueError('Unexpected grid')
            timings[tag[0]+'_'+q['id']] = float(parts['time'])
    refs = {q['id']:q for q in cases}
    results = []
    for line in (out/'full.jsonl').read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        tag, name = row['input'].split('_', 1)
        case = refs[name]
        if row['prompt'] != case['question'] or row['image_tokens'] != 10549:
            raise ValueError('Prompt or image mismatch')
        scores = grade(case['expected'], row['prediction'], case['fmt'], blind=True)
        duration = timings.pop(row['input'])
        results.append(dict(id=name, profile=PROFILES[tag], vision_s=duration, lm_s=row['lm_s'],
                            sum_s=duration+row['lm_s'], **scores))
    if timings:
        raise ValueError('Missing measurements')
    (out/'full-scores.json').write_text(json.dumps(results, indent=2), encoding='utf8')
    for profile in PROFILES.values():
        rows = [r for r in results if r['profile'] == profile]
        print(profile, sum(r['exact'] for r in rows), '/', sum(r['fields'] for r in rows),
              'mean seconds', {k:round(sum(r[k] for r in rows)/len(rows), 3)
                               for k in ('vision_s', 'lm_s', 'sum_s')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, default=ROOT/'models')
    p.add_argument('--bin', type=Path, default=ROOT/'build/strata/Release')
    p.add_argument('--tokenizer', type=Path, default=ROOT/'build/strata_tokenizer')
    p.add_argument('--cases', type=Path, default=ROOT/'build/native/counted.json')
    p.add_argument('--port', type=int, default=18567)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', nargs='+', choices=['full','score','refine-s','refine-d'],
                   default=['full','score','refine-s','refine-d'])
    args = p.parse_args()
    for name in ('models', 'bin', 'tokenizer', 'cases', 'out'):
        setattr(args, name, getattr(args, name).resolve())
    cases = json.loads(args.cases.read_text(encoding='utf8'))
    if len(cases) != 6 or len({c['id'] for c in cases}) != 6:
        p.error('Expected the six 4K cases')
    for case in cases:
        if not case['id'].isalnum() or Path(case['file']).name != case['file']:
            p.error('Invalid case id or filename')
        if args.steps == ['score']:
            continue
        image = args.cases.parent/case['file']
        if not image.is_file():
            p.error(f'Provide the original capture next to the case manifest: {image}')
        if hashlib.sha256(image.read_bytes()).hexdigest() != case['sha256']:
            p.error('Input differs from captured screen')
    args.out.mkdir(parents=True, exist_ok=True)
    for step in args.steps:
        if step == 'full':
            encode_replay(args, cases)
        elif step == 'score':
            score(args.out, cases)
        elif os.name != 'nt':
            p.error('The benchmark server launcher targets Windows')
        else:
            refine(args, step[-1])
            verify_refinement(args.out/step, step[-1], cases)


if __name__ == '__main__':
    main()
