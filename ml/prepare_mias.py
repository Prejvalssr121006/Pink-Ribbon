"""Prepare research-only 224×224 lesion crops from two locally checked-out MIAS mirrors.

J Suckling et al. (1994) The Mammographic Image Analysis Society Digital
Mammogram Database. Exerpta Medica, International Congress Series 1069:375–378.
Use the separate Licence.txt in the metadata repository. Do not redistribute images.

python prepare_mias.py /path/to/mias-dataset /path/to/Crop_images_Mini_MIAS /empty/output
Metadata github.com/mathewjose47/mias-dataset d278fd23949160e6e30c14f8a7f2295438d93823
Crops github.com/DreamnovaCesar/Crop_images_Mini_MIAS 4c9779a9bb565c31097236e16fb6574273e4af91
"""
import sys
import shutil
from collections import defaultdict, Counter
from pathlib import Path
from PIL import Image


def prepare(metadata, crops, output):
    rows = defaultdict(list)
    for line in (metadata / 'Info.txt').read_text().splitlines():
        row = line.split()
        if len(row) >= 7 and row[3] in ('B','M'):
            rows[row[0]].append(row)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Use an empty folder')
    counts = Counter()
    for name in ('Benign', 'Malignant'):
        for src in sorted((crops / 'app/src/data' / ('Crop_'+name)).glob('mdb*.png')):
            key = src.name[:6]
            if 'copia' in src.name or len(rows[key]) != 1:
                continue
            # This mirror reverses the two class names. Take truth from MIAS metadata only.
            label = {'B':'Benign','M':'Malignant'}[rows[key][0][3]]
            with Image.open(src) as im:
                if im.size != (224,224):
                    raise ValueError(src)
                im.verify()
            dest = output / f'{key}_{label}_cropped.png'
            if dest.exists():
                raise ValueError('Duplicate film '+key)
            shutil.copyfile(src, dest)
            counts[label] += 1
    if counts != {'Benign':56, 'Malignant':46}:
        raise ValueError(f'Unexpected data distribution {counts}')
    print(counts)


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
