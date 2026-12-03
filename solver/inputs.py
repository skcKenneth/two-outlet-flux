"""Load the named Imperial College image and check it against the measured input."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .fv import array_hash


HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / 'sources.json').read_bytes())


def load_labels(path: Path):
    path = Path(path)
    name = path.stem
    if name not in SOURCES or path.suffix.lower() != '.7z':
        raise ValueError('Expected one of the original Figshare archives S1.7z through S9.7z')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != SOURCES[name]['archive_sha256']:
        raise ValueError(f'Archive checksum mismatch for {name}')
    # Windows tar is libarchive; on Linux, prefer the distinct bsdtar command.
    tar = shutil.which('bsdtar') or shutil.which('tar')
    if not tar:
        raise RuntimeError('Reading a Figshare archive requires bsdtar with 7z support')
    raw = subprocess.check_output([tar, '-xOf', str(path.resolve()), '--', f'{name}.raw'])
    if hashlib.sha256(raw).hexdigest() != SOURCES[name]['raw_sha256']:
        raise ValueError(f'Voxel checksum mismatch for {name}')
    return np.frombuffer(raw, dtype=np.uint8).reshape(300, 300, 300)


def volume_field(path, n):
    if path is None:
        if n != 48:
            raise ValueError('Supply the source .7z archive for grids other than the bundled 48-cubed example')
        specimen = 'S1'
        with np.load(HERE / 'S1_48.npz', allow_pickle=False) as packed:
            field = packed['conductivity']
    else:
        specimen = path.stem
        cube = load_labels(path)[54:246, 54:246, 54:246]
        block = 192 // n
        counts = cube.reshape(n, block, n, block, n, block).sum(axis=(1, 3, 5), dtype=np.int32)
        field = (block**3 + 99 * counts) / float(block**3)
    if array_hash(field) != SOURCES[specimen]['fields'][str(n)]:
        raise ValueError(f'Prepared field differs from the registered {specimen} at grid {n}')
    return specimen, field
