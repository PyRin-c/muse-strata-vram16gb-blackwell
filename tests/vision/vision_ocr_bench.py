"""Run the fixed V5 4K OCR comparison offline on Windows. Requires patches through 0013."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from vision_ocr_cards import create
from vision_ocr import HERE, ROOT, MODEL, MMPROJ

CARDS = ['pilot', 'digits', 'parts', 'kana']
METHODS = dict(base='default', dense='4k', sp='4k-spatial', sel='4k-select12',
               detail='4k-detail', ocr='4k-ocr', cpu='4k-ocr', stock='default')
FORMS = dict(bform='default', sform='4k-spatial', lform='4k-select12',
             eform='4k-detail', oform='4k-ocr')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, default=ROOT/'models')
    p.add_argument('--bin', type=Path, default=ROOT/'build/strata/Release')
    p.add_argument('--out', type=Path, default=ROOT/'build/ocr-run')
    p.add_argument('--keep-features', action='store_true')
    args = p.parse_args()
    output = args.out.resolve()
    models = args.models.resolve()
    engine = args.bin.resolve()/'strata-glimmer.exe'
    probe = args.bin.resolve()/'glimmer_vision_probe.exe'
    small = ROOT/'vendor/Strata/app/desktop/src-tauri/icons/ios/AppIcon-20x20@1x.png'
    for path in (engine, probe, small, models/MODEL, models/MMPROJ):
        if not path.is_file():
            p.error(f'Missing {path}')
    output.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, NCXV_THREADS='24', PYTHONUTF8='1')
    subprocess.run([probe], check=True, env=env)
    create(output/'cards', Path(os.environ['WINDIR'])/'Fonts')
    subprocess.run(['powershell.exe', '-NoProfile', '-File', HERE/'vision_fixtures.ps1',
                    '-OutputDir', output/'forms'], check=True, env=env)
    tokenizer = output/'tokenizer'
    tokenizer.mkdir()
    subprocess.run([engine, '--export-tokenizer', models/MODEL, tokenizer], check=True, env=env)
    python = [sys.executable, '-B']
    runner = python + [HERE/'vision_ocr.py', '--models', models, '--exe', engine,
                       '--template', tokenizer/'chat_template.jinja']
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        features = output if args.keep_features else Path(tmp)

        def encode(method, profile, names, folder):
            cpu = method in ('cpu','stock')
            command = [probe, models/MMPROJ, 'cpu' if cpu else 'resident']
            if not cpu:
                command.extend([small, '-'])
            for name in names:
                command.extend([output/folder/(name+'.png'), features/f'{method}_{name}.f32'])
            print('Encoding', method, flush=True)
            with (output/(method+'.out')).open('wb') as stdout, (output/(method+'.log')).open('wb') as stderr:
                subprocess.run(command, check=True, stdout=stdout, stderr=stderr,
                               env=dict(env, GLIMMER_VISION_PROFILE=profile))
        for method, profile in METHODS.items():
            encode(method, profile, CARDS, 'cards')
        for method, profile in FORMS.items():
            names = ['table', 'roi', 'roi_digit'] if method=='bform' else ['table']
            encode(method, profile, names, 'forms')
        subprocess.run(runner + ['--out', output/'eval.jsonl'] +
                       [features/f'{m}_{c}.f32' for c in CARDS for m in METHODS], check=True, env=env)
        inputs = [features/f'{m}_table.f32' for m in FORMS]
        inputs += [features/'bform_roi.f32', features/'bform_roi_digit.f32']
        subprocess.run(runner + ['--form', '--out', output/'forms_eval.jsonl'] + inputs, check=True, env=env)
        subprocess.run(runner + ['--native-profile', '4k-ocr', '--out', output/'native.jsonl',
                                  output/'cards/pilot.png'], check=True, env=env)
    native = json.loads((output/'native.jsonl').read_text(encoding='utf8'))
    cases = [json.loads(line) for line in (output/'eval.jsonl').read_text(encoding='utf8').splitlines()]
    replay = next(r for r in cases if r['input']=='cpu_pilot')
    if native['generation_ids'] != replay['generation_ids']:
        raise RuntimeError('Native vs replay mismatch on CPU calibration image; inspect raw answers')
    subprocess.run(python + [HERE/'score_vision_ocr.py', '--out', output/'scores.csv',
                              '--cards', output/'cards', '--forms', output/'forms',
                              output/'eval.jsonl', output/'forms_eval.jsonl'], check=True, env=env)


if __name__ == '__main__':
    main()
