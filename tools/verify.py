"""Offline checks for the released data and five final paired comparisons."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def rows(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_split():
    assert digest(ROOT / 'data/manifest.csv') == '2e0232910cdc21e61baa4950127e8295b4870cedbebb2a0d1f0abb678e37d1a7'
    assert digest(RESULTS / 'm123/split.csv') == '0b38355fc76b7a3f1a4ec9524598a6c5b97abccc0fc7d286f9912a0f90e70308'
    records = rows('data/recordings.csv')
    split = {r['recording']: r['split'] for r in records}
    assert len(records) == len(split) == 23
    frames = rows('data/manifest.csv')
    groups = {r['key']: split[r['key'].split('__')[0]] for r in frames}
    assert len(groups) == len(frames) == 8672
    assert Counter(groups.values()) == {'train': 4769, 'val': 2254, 'test': 1649}
    assert Counter(k.split('__')[0] for k in groups) == {
        r['recording']: int(r['frames']) for r in records
    }
    selected = rows('results/m123/split.csv')
    assert {r['key']: r['group'] for r in selected} == {k:v for k,v in groups.items() if v!='test'}
    assert all(frames[int(r['index'])]['key'] == r['key'] for r in selected)
    held = rows('results/m123/frames.csv')
    assert len(held) == 1649
    assert {r['key'] for r in held} == {k for k,v in groups.items() if v == 'test'}
    assert len(rows('data/ros-windows.csv')) == 2034
    assert len(rows('data/ros-inventory.csv')) == 115
    print('Split OK | 23 distinct recordings and 1,649 held-out frame identifiers')


def check_perception():
    folder = RESULTS / 'm123'
    history = json.loads((folder / 'history.json').read_bytes())
    assert len(history) == 206
    assert digest(folder / 'history.json') == 'ea815e202179fe0a479f850bc067f142d82b5b14f699ffa2c5573c48ac44ab7f'
    targets = rows('results/m123/checkpoints.csv')
    assert len(targets) == 9
    for target in targets:
        subset = [r for r in history if r['model'] == target['model'] and r['seed'] == int(target['seed'])]
        best = max(subset, key=lambda r: r['all_pixels']['mIoU_present'])
        assert best['epoch'] == int(target['epoch'])
        assert math.isclose(best['all_pixels']['mIoU_present'], float(target['val_mIoU']))
    data = rows('results/m123/perception.csv')
    assert len(data) == 18
    for r in data:
        tp, fp, fn = (int(r['gravel_'+col]) for col in ['TP','FP','FN'])
        for name, value in [('IoU',tp/(tp+fp+fn)), ('precision',tp/(tp+fp)),
                            ('recall',tp/(tp+fn)), ('F1',2*tp/(2*tp+fp+fn))]:
            assert math.isclose(float(r['gravel_'+name]), value)
    summary = rows('results/m123/summary.csv')
    assert len(summary) == 6
    for r in summary:
        group = [x for x in data if x['region']==r['region'] and x['model']==r['model']]
        assert {x['seed'] for x in group} == {'42','43','44'}
        for field in ['gravel_IoU','gravel_recall','gravel_precision','gravel_F1','mIoU_present']:
            nums = [100*float(x[field]) for x in group]
            assert round(statistics.mean(nums),5) == float(r[field+'_pct'])
            assert round(statistics.stdev(nums),5) == float(r[field+'_sd_pp'])
    print('Perception OK | nine selected epochs, gravel confusion counts and seed summaries')


def check_reported():
    # Rounding check only. Event-level output was unavailable for M7.2.
    d = {r['method']:float(r['grip_MAE']) for r in rows('results/m72/reported.csv') if r['grip_MAE']}
    change = 100*(1-d['adaptive_M63']/d['Audi_inspired'])
    assert round(change,2) == 10.01
    print(f'M7.2 arithmetic only | {change:.2f}% lower MAE from reported means')


def check_final():
    folder = RESULTS / 'm74'
    archive = folder / 'goose_m74_backup.zip'
    assert digest(archive) == 'f842ce9bf02cf060179b2f30c848a9d0f23c6a87696ba5276f0d45a35a240bc4'
    with zipfile.ZipFile(archive) as z:
        for p in list(folder.glob('*.csv'))+list(folder.glob('*.svg'))+[
            folder/'locked_policy.json', folder/'protocol.json', folder/'complete.json',
            ROOT/'src/experiment.py', ROOT/'src/plant.cpp'
        ]:
            assert p.read_bytes() == z.read('goose_m74/'+p.name), p.name
    with tempfile.TemporaryDirectory() as tmp:
        # Use a scratch directory so verification never edits the saved run.
        root = Path(tmp)
        (root / archive.name).write_bytes(archive.read_bytes())
        script = root / 'verify_results.py'
        script.write_bytes((folder / script.name).read_bytes())
        proc = subprocess.run([sys.executable, str(script)], cwd=root, check=True,
                              stdout=subprocess.PIPE, text=True)
        result = json.loads(proc.stdout)
        assert result['files_verified'] == 43 and len(result['tests']) == 5
        assert result['entries'] == 1244 and result['roads'] == 1044
        saved = json.loads((folder/'verification.json').read_bytes())
        for field, value in saved['descriptive'].items():
            assert math.isclose(result['descriptive'][field], value, abs_tol=1e-8)
        for name, outcome, estimate, lo, hi in result['tests']:
            print(f'{name:10} {outcome:13} {estimate:+.3f}  99% [{lo:+.3f}, {hi:+.3f}]')
        print('M7.4 OK | 43 file digests, 1,244 entries, five paired road intervals')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Verification requires assertions. Use Python without -O.')
    check_split()
    check_perception()
    check_reported()
    check_final()
