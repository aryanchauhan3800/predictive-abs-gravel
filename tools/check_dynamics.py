"""Compile the published model and exercise the original worker's built-in tests."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import experiment


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use Python without -O for verification.')
    assert (ROOT / 'src/plant.cpp').read_text() == experiment.CPP
    experiment.initialize()
    with tempfile.TemporaryDirectory() as folder:
        exe, compiler = experiment.compile_engine(Path(folder))
        print(compiler)
        experiment.selftest(exe)
