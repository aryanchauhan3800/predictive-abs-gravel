"""Validate and split local GOOSE release ZIPs into the 128 MiB Kaggle input parts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

DATA = Path(__file__).resolve().parents[1] / 'data'
NAMES = ('2d_train', '2d_val', '3d_train', '3d_val')
SIZE = 128 * 1024**2


def prepare(source, dest):
    expected = json.loads((DATA/'checksums.json').read_bytes())
    for archive in NAMES:
        path = source / (archive+'.zip')
        if not path.is_file():
            raise FileNotFoundError(path)
    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    for archive in NAMES:
        print('Checking', archive, flush=True)
        with (source / (archive+'.zip')).open('rb') as f:
            i = 0
            while data := f.read(SIZE):
                name = f'{archive}_{i:04}.part'
                sha = hashlib.sha256(data).hexdigest()
                if expected.get(name) != sha:
                    raise ValueError('Archive differs from the recorded GOOSE release at '+name)
                out = dest / name
                if out.exists():
                    if hashlib.sha256(out.read_bytes()).hexdigest() != sha:
                        raise ValueError('Existing part differs at '+name)
                else:
                    tmp = out.with_suffix('.writing')
                    with tmp.open('xb') as dst:
                        dst.write(data)
                    tmp.rename(out)
                seen.add(name)
                i += 1
    if seen != set(expected) or {p.name for p in dest.glob('*.part')} != seen:
        raise ValueError('Missing or additional parts. Use an isolated output directory.')
    for name in ['manifest.csv','checksums.json','goose_label_mapping.csv','ATTRIBUTION.txt','LICENSE']:
        out = dest / name
        if out.exists() and out.read_bytes() != (DATA/name).read_bytes():
            raise ValueError('Refusing to replace different metadata at '+str(out))
        if not out.exists():
            shutil.copyfile(DATA/name, out)
    print('Verified',len(seen),'parts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Directory containing four original ZIP files')
    parser.add_argument('destination', type=Path, help='Dedicated directory for the input parts')
    args = parser.parse_args()
    prepare(args.source, args.destination)
