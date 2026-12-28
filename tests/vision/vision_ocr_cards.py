"""Reproducible 4K OCR test fixtures, with references kept outside image files."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFont

CASES = [
    ('pilot', '0123456789', 6, 'consola.ttf', [80, 56, 40, 28]),
    ('digits', '0123456789', 6, 'arial.ttf', [30, 72, 44, 54]),
    ('parts', 'ABCDEFGHJKLMNPRSTUVWXYZ23456789', 6, 'consolab.ttf', [54, 34, 72, 44]),
    ('kana', 'アイウエオカキクケコサシスセソタチツテトナニヌネノマミムメモヤユヨラリルレロワ', 5, 'meiryo.ttc', [48, 72, 56, 36]),
]


def create(output, fonts):
    output.mkdir(parents=True, exist_ok=False)
    refs = {}
    for n, (key, alphabet, length, font_name, sizes) in enumerate(CASES):
        rng = random.Random(28122026 + n)
        card = Image.new('RGB', (3840, 2160), 'white')
        draw = ImageDraw.Draw(card)
        values = []
        for i, size in enumerate(sizes):
            font = ImageFont.truetype(str(fonts / font_name), size)
            for j in range(3):
                text = ''.join(rng.choices(alphabet, k=length))
                x = 640 + 1280 * j + rng.randint(-50, 50)
                y = 270 + 540 * i + rng.randint(-10, 10)
                draw.text((x, y), text, font=font, anchor='mm', fill='#171d28')
                values.append(text)
        file = output / (key + '.png')
        card.save(file)
        refs[key] = dict(rows=4, cols=3, sizes=sizes, strings=values, font=font_name,
                         image_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (output / 'truth.json').write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('build/ocr/cards'))
    parser.add_argument('--fonts', type=Path, default=Path('C:/Windows/Fonts'))
    args = parser.parse_args()
    create(args.out, args.fonts)
