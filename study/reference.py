"""Construct the registered 3D material fields and score returned solutions."""
import math

import numpy as np
from scipy import sparse

from solver import fv, reference
from solver.inputs import SOURCES, load_labels
from study import support


def field_from_archive(archive, n):
    labels = load_labels(archive)
    cube = labels[54:246, 54:246, 54:246]
    if 192 % n == 0:
        k = 192 // n
        solid = cube.reshape(n, k, n, k, n, k).sum(axis=(1, 3, 5), dtype=np.int32)
        field = (k**3 + 99 * solid) / float(k**3)
    else:
        # Work in integer units of 1/n input voxels along each axis.
        cell = 192 * np.arange(n)[:, None]
        voxel = n * np.arange(192)[None, :]
        length = np.maximum(0, np.minimum(cell+192, voxel+n) - np.maximum(cell, voxel))
        weights = sparse.csr_matrix(length)
        counts = cube
        for axis in range(3):
            arr = np.moveaxis(counts, axis, 0)
            acc = weights @ arr.reshape(192, -1)
            counts = np.moveaxis(acc.reshape(n, *arr.shape[1:]), 0, axis)
        if counts.sum(dtype=np.int64) != cube.sum(dtype=np.int64) * n**3:
            raise ArithmeticError("Voxel-overlap projection did not conserve the solid phase")
        field = (192**3 + 99 * counts) / float(192**3)
    field = np.ascontiguousarray(field)
    expected = SOURCES[archive.stem]['fields'].get(str(n))
    if expected and fv.array_hash(field) != expected:
        raise ValueError("Volume grid differs from its historical registration")
    return field


def reference_files(where, pinned, group, field):
    key = '3d_{specimen}_N{n}'.format(**group)
    base = where / key
    receipt_file, vector_file = base.with_suffix(".json"), base.with_suffix(".npy")
    if not receipt_file.exists() and not pinned:
        where.mkdir(parents=True, exist_ok=True)
        system = fv.assemble(field)
        vector, receipt = reference.build_reference(system)
        with vector_file.open("xb") as stream:
            np.save(stream, vector, allow_pickle=False)
        receipt.update(vector_sha256=support.sha(vector_file), field_sha256=fv.array_hash(field))
        support.write_new(receipt_file, receipt)
    ref = support.read(receipt_file)
    refs = dict(receipt_sha256=support.sha(receipt_file), vector_sha256=support.sha(vector_file),
                field_sha256=ref["field_sha256"], system_sha256=ref["system_sha256"])
    if (ref["vector_sha256"] != refs["vector_sha256"] or refs["field_sha256"] != fv.array_hash(field)
            or (pinned and pinned[key] != refs)):
        raise ValueError("Reference identity failed for " + key)
    return np.load(vector_file, mmap_mode="r", allow_pickle=False), ref, refs


def offline_score(s, x, delivered, xref, ref):
    if x is None or not np.isfinite(x).all() or s.signature() != ref['system_sha256']:
        raise ArithmeticError("Missing candidate or mismatched reference")
    e = x-xref
    extra = (reference.EPS * reference.norm_upper(np.abs(x)+np.abs(xref)) *
             math.sqrt(2*s.A.diagonal().max()+s.diagonal_allowance))
    energy = ((math.hypot(s.energy(e), math.sqrt(s.diagonal_allowance)*reference.norm_upper(e))
              *(1+reference.gamma(8*x.size+64))+extra)/ref['energy_scale_lower']+ref['delta_energy'])
    flux = {}
    for key, value in delivered.items():
        v = ref['flux'][key]
        delta = reference.up(v['delta'] + reference.up(reference.EPS*(abs(value)+abs(v['J_ref']))))
        flux[key] = dict(uncertainty=delta, upper=reference.up(abs(value-v['J_ref'])+delta),
                         lower=max(0., float(np.nextafter(abs(value-v['J_ref'])-delta,-np.inf))))
    return dict(energy_upper=reference.up(energy), energy_reference=ref['delta_energy'], flux=flux)
