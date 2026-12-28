"""Test a simple automatic cropper on repeated, aligned, flat-background panels."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from PIL import Image

from score_vision_ocr import score
from vision_ocr import HERE, ROOT, MMPROJ, FORM_PROMPT


def boxes(image):
    """Use the grid detector under test, including its safety limits and padding."""
    sys.path.insert(0, str(ROOT / 'vendor/Strata/terminal'))
    from serve.muse_regions import detect
    layout, regions = detect(image)
    if layout != 'grid':
        raise ValueError('No regular panel grid detected')
    return regions


def evaluate(folder, raw, answer_file):
    records = [json.loads(line) for line in raw.read_text(encoding='utf8').splitlines()]
    truth = answer_file.read_text(encoding='utf-8-sig').split()
    if len(records) * 15 != len(truth):
        raise ValueError('Grid does not match the number of reference fields')
    rows = []
    for i, r in enumerate(records):
        if r['input'] != f'panel_{i+1:02}':
            raise ValueError(r['input'])
        ref = truth[i*15:i*15+15]
        rows.append(dict(panel=i+1, **score(ref, r['prediction']), reference=' '.join(ref),
                         prediction=r['prediction'], image_tokens=r['image_tokens'], lm_s=r['lm_s']))
    with (folder/'results.csv').open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    exact, total, edits, chars, pages = (sum(row[k] for row in rows)
                                         for k in ('exact','fields','edits','chars','page'))
    print(f'{exact}/{total}  CER {edits}/{chars} ({edits/chars:.2%})  perfect panels {pages}/{len(rows)}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'build/ocr-run')
    p.add_argument('--models', type=Path, default=ROOT/'models')
    p.add_argument('--bin', type=Path, default=ROOT/'build/strata/Release')
    p.add_argument('--template', type=Path)
    p.add_argument('--compare', action='store_true',
                   help='Use identical numbered prompts for full images and crops. Requires --keep-features in the main run.')
    args = p.parse_args()
    root = args.run.resolve()
    out = root/('panels-id' if args.compare else 'panels')
    controls = {'whole-default': root/'bform_table.f32', 'whole-4k': root/'oform_table.f32'}
    if args.compare and not all(f.is_file() for f in controls.values()):
        p.error('Missing full-image features. Run vision_ocr_bench.py with --keep-features.')
    out.mkdir()
    t = time.perf_counter()
    image = Image.open(root/'forms/table.png').convert('RGB')
    bounds = boxes(image)
    elapsed = time.perf_counter()-t
    (out/'grid.json').write_text(json.dumps(dict(load_detect_s=elapsed, boxes=bounds), indent=2))
    names = [f'panel_{i+1:02}' for i in range(len(bounds))]
    for name, b in zip(names, bounds):
        image.crop(b).save(out/(name+'.png'))
    small = ROOT/'vendor/Strata/app/desktop/src-tauri/icons/ios/AppIcon-20x20@1x.png'
    env = dict(os.environ, GLIMMER_VISION_PROFILE='default', PYTHONUTF8='1')
    raw = out/'answers.jsonl'
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        features = [Path(tmp)/(name+'.f32') for name in names]
        cmd = [args.bin/'glimmer_vision_probe.exe', args.models/MMPROJ, 'resident', small, '-']
        for name, file in zip(names, features):
            cmd.extend([out/(name+'.png'), file])
        with (out/'vision.out').open('wb') as stdout, (out/'vision.log').open('wb') as stderr:
            subprocess.run(cmd, check=True, stdout=stdout, stderr=stderr, env=env)
        prompt = 'In the inspection panel shown, transcribe the ' + FORM_PROMPT.split('transcribe the ')[1]
        runner = [sys.executable, '-B', HERE/'vision_ocr.py', '--models', args.models,
                  '--exe', args.bin/'strata-glimmer.exe', '--template',
                  args.template or root/'tokenizer/chat_template.jinja']
        query = ['--by-panel'] if args.compare else ['--prompt', prompt]
        subprocess.run(runner + query + ['--out', raw, *features], check=True, env=env)
    evaluate(out, raw, root/'forms/table-codes.txt')
    if args.compare:
        for label, file in controls.items():
            folder = out/label
            folder.mkdir()
            raw = folder/'answers.jsonl'
            subprocess.run(runner + query + ['--out', raw] + [file]*len(names), check=True, env=env)
            evaluate(folder, raw, root/'forms/table-codes.txt')


if __name__ == '__main__':
    main()
