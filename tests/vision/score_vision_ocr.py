"""Score fixed-layout transcription, retaining every missing or extra character."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def distance(a, b):
    costs = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        row = [i]
        for j, right in enumerate(b, 1):
            row.append(min(row[-1]+1, costs[j]+1, costs[j-1]+(left != right)))
        costs = row
    return costs[-1]


def score(reference, prediction):
    # Compare by reading position. Deliberately do not realign dropped or extra fields.
    observed = prediction.split()
    expected = ''.join(reference)
    edits = distance(expected, ''.join(observed))
    matched = sum(x == y for x, y in zip(reference, observed))
    unordered = sum((Counter(reference) & Counter(observed)).values())
    return dict(exact=matched, unordered=unordered, fields=len(reference), outputs=len(observed), edits=edits,
                chars=len(expected), cer=edits/len(expected), page=reference == observed)


def grade(reference, prediction, fmt, *, blind=False):
    """Grade HTTP and feature-replay predictions with the same rules."""
    if blind:
        prediction = '\n'.join(s for s in prediction.splitlines() if s.strip() != 'NONE')
    if fmt == 'fields':
        return score(reference, prediction)
    if fmt != 'lines':
        raise ValueError(f'Unknown reference format: {fmt}')
    # Preserve multiword labels when checking order. CER ignores whitespace.
    values = [' '.join(line.split()) for line in prediction.splitlines() if line.strip()]
    text = ''.join(''.join(reference).split())
    edits = distance(text, ''.join(prediction.split()))
    return dict(exact=sum(a == b for a, b in zip(reference, values)),
                fields=len(reference), outputs=len(values), page=reference == values,
                chars=len(text), edits=edits, cer=edits/len(text))


def evaluate(cards, forms, inputs):
    truth = json.loads((cards/'truth.json').read_text(encoding='utf8'))
    for name, ref in truth.items():
        if hashlib.sha256((cards/(name+'.png')).read_bytes()).hexdigest() != ref['image_sha256']:
            raise ValueError(f'Image hash mismatch: {name}')
    for path in inputs:
        for line in path.read_text(encoding='utf8').splitlines():
            r = json.loads(line)
            tag = r['input']
            method, _, image = tag.partition('_')
            if not image:
                method, image = 'native', tag
            if image in truth:
                ref = truth[image]['strings']
                group = 'calibration' if image == 'pilot' else 'cards'
            else:
                if image not in ('table', 'roi', 'roi_digit'):
                    raise ValueError(tag)
                key = 'digit' if image == 'roi_digit' else 'table'
                ref = (forms/(key+'-08.txt')).read_text(encoding='utf-8-sig').split()
                group = 'form' if image == 'table' else 'known_region'
            yield dict(group=group, method=method, input=image, **score(ref, r['prediction']),
                       image_tokens=r['image_tokens'], lm_s=r['lm_s'], reference=' '.join(ref),
                       prediction=r['prediction'], stop=r['status'].split()[5])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path, nargs='+')
    p.add_argument('--cards', type=Path, default=Path('build/ocr/cards'))
    p.add_argument('--forms', type=Path, default=Path('build/ocr/forms'))
    p.add_argument('--out', type=Path, default=Path('build/ocr/scores.csv'))
    args = p.parse_args()
    rows = list(evaluate(args.cards, args.forms, args.results))
    if not rows or len({(r['method'], r['input']) for r in rows}) != len(rows):
        raise ValueError('Expected exactly one prediction per measured method and input')
    with args.out.open('w', newline='', encoding='utf-8-sig') as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for group, method in sorted({(r['group'], r['method']) for r in rows}):
        selected = [r for r in rows if r['group']==group and r['method']==method]
        exact, fields, edits, chars = (sum(r[k] for r in selected)
                                       for k in ('exact', 'fields', 'edits', 'chars'))
        print(f'{group:14} {method:10} {exact}/{fields}  CER {edits}/{chars} ({edits/chars:.2%})')


if __name__ == '__main__':
    main()
