"""Direct Fourier Method (DFM), after Recon_DFT.py of Tomviz.

Tomviz is Copyright (c) 2014-2021, Kitware, Inc.; its BSD license is in LICENSE-Tomviz.txt.

The Fourier transform of a projection is a slice through the transform of the volume. Every slice is
spread over the nearest grid points (bilinear weights), the grid is divided by the sum of the weights
and transformed back. Changed from the original: any axis position and in-plane tilt, all grid points
of a slice at once, and the volume lies like those of the other 3.x operators.
"""
import json
import os

import numpy as np
import tomviz.nodes
from scipy import fft, ndimage, sparse


class Canceled(Exception):
    pass


def straighten(stack, center, tilt_deg, check=lambda: None):
    """Turn the frames so that the axis is vertical, at column `center` in the middle row."""
    if tilt_deg == 0:
        return stack
    phi = np.deg2rad(tilt_deg)
    turn = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])   # (row, column)
    pivot = np.array([(stack.shape[1] - 1) / 2, center])
    out = np.empty_like(stack)
    for i, frame in enumerate(stack):
        check()
        out[i] = ndimage.affine_transform(frame, turn, pivot - turn @ pivot, order=3)
    return out


def dfm(stack, angles_deg, center, origin=None, check=lambda: None):
    """Volume (rows, depth, columns) from projections (tilt, rows, columns).

    center: column of the rotation axis. origin: where the axis goes in the volume, in depth and
    columns; the middle, (columns - 1) / 2, if None.
    """
    n_tilts, rows, n = stack.shape
    origin = (n - 1) / 2 if origin is None else origin
    half, padded = n // 2 + 1, 2 * n
    k = np.arange(n + 1) * n / padded                    # along a slice, in steps of the grid
    # Phases that put the rotation axis at zero, so that the transform is smooth.
    phase = np.exp(2j * np.pi * np.arange(n + 1) * center / padded).astype(np.complex64)
    slices = np.empty((n_tilts, n + 1, rows), np.complex64)
    places, sources, weights = [], [], []
    for a, angle in enumerate(np.deg2rad(angles_deg)):
        check()
        f = fft.fft(fft.rfft(stack[a], padded, axis=1, workers=-1) * phase, axis=0, workers=-1)
        ky, kz = np.cos(angle) * k, np.sin(angle) * k
        if np.sin(angle) < 0:                            # only kz >= 0 is stored: use F(-k) = F(k)*
            ky, kz = -ky, -kz
            f = np.conj(f[-np.arange(rows) % rows])
        slices[a] = f.T
        ky, kz = np.round(ky, 9), np.round(kz, 9)        # -0.0000001 is grid point 0, not -1
        y0, z0 = np.floor(ky).astype(int), np.floor(kz).astype(int)
        for y, wy in ((y0, 1 - ky + y0), (y0 + 1, ky - y0)):
            for z, wz in ((z0, 1 - kz + z0), (z0 + 1, kz - z0)):
                good = (wy * wz > 0) & (z < half) & (y < n)
                places.append(((y % n) * half + z)[good])
                sources.append((a * (n + 1) + np.arange(n + 1))[good])
                weights.append((wy * wz)[good])
    places, sources, weights = map(np.concatenate, (places, sources, weights))
    total = np.bincount(places, weights, n * half)
    spread = sparse.csr_matrix(((weights / total[places]).astype(np.float32), (places, sources)),
                               shape=(n * half, n_tilts * (n + 1)))
    slices = slices.reshape(-1, rows)
    grid = np.empty((rows, n, half), np.complex64)       # (rows, columns, depth)
    shift = np.exp(-2j * np.pi * origin * (fft.fftfreq(n)[:, None] + np.arange(half) / n)
                   ).astype(np.complex64)
    step = 32
    for r in range(0, rows, step):
        check()
        part = np.asarray(spread @ slices[:, r:r + step]).T.reshape(-1, n, half)
        grid[r:r + step] = part * shift
    del slices
    check()
    volume = fft.irfftn(grid, (rows, n, n), axes=(0, 1, 2), workers=-1, overwrite_x=True)
    return volume.transpose(0, 2, 1).astype(np.float32), float((total > 0).mean())


class ReconstructDFM(tomviz.nodes.TransformNode):

    def _check(self):
        if self.canceled:
            raise Canceled

    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs['volume'], **parameters)
        except Canceled:
            print('ReconstructDFM: canceled')
            return None

    def _run(self, ds, rotation_axis=1, axis_file='', manual_axis=False, rotation_center=-1.0,
             axis_tilt_deg=0.0, axis_reference_row=-1.0, positivity=False):
        along_y = int(rotation_axis) == 0
        order = (2, 1, 0) if along_y else (2, 0, 1)      # to (tilt, rows along the axis, columns)
        n_tilts, rows, columns = (ds.active_scalars.shape[i] for i in order)
        angles = ds.tilt_angles
        if angles is None or len(angles) != n_tilts:
            raise ValueError('Tilt angles for all %d projections are needed' % n_tilts)
        if not np.isfinite(angles).all():
            raise ValueError('Some tilt angles are not numbers')
        center, tilt = self._axis(rows, columns, axis_file, manual_axis, rotation_center,
                                  axis_tilt_deg, axis_reference_row)
        print('ReconstructDFM: center %.3f in the middle row, tilt %.3f deg' % (center, tilt))
        out = ds.empty_copy()
        for name in ds.scalars_names:
            stack = np.array(ds.scalars(name).transpose(order), dtype=np.float32, order='C')
            bad = ~np.isfinite(stack)
            if bad.any():
                print('  %s: %d pixels that are not numbers set to 0' % (name, bad.sum()))
                stack[bad] = 0
            stack = straighten(stack, center, tilt, self._check)
            volume, filled = dfm(stack, angles, center, check=self._check)
            if positivity:
                np.maximum(volume, 0, out=volume)
            print('  %s: %.0f%% of the Fourier grid is measured' % (name, 100 * filled))
            out.set_scalars(name, np.ascontiguousarray(
                volume.transpose(2, 0, 1) if along_y else volume))
        out.active_name = ds.active_name
        out.tilt_angles = None
        out.tilt_axis = None
        if ds.spacing is not None:
            sx, sy = ds.spacing[:2]
            out.spacing = (sx, sy, sx if along_y else sy)
        return {'volume': out}

    @staticmethod
    def _axis(rows, columns, axis_file, manual, center, tilt, row):
        """Column of the axis in the middle row, and its tilt in degrees."""
        if manual:
            center = (columns - 1) / 2 if center < 0 else center
            row = rows // 2 if row < 0 else row
        elif (axis_file or '').strip():
            if not os.path.isfile(axis_file):
                raise ValueError('File not found: %s. Choose a rotation_axis.json, or leave it blank '
                                 'to use the middle of the image' % axis_file)
            with open(axis_file, encoding='utf-8') as f:
                axis = json.load(f)
            center, tilt, row = (float(axis[k]) for k in
                                 ('rotation_center', 'axis_tilt_deg', 'axis_reference_row'))
            if axis.get('status') == 'provisional':
                print('ReconstructDFM: WARNING the rotation axis in this file is uncertain')
        else:
            center, tilt, row = (columns - 1) / 2, 0.0, (rows - 1) / 2
        if not (np.isfinite([center, tilt, row]).all() and 0 <= center <= columns - 1
                and abs(tilt) < 90):
            raise ValueError('Invalid axis: center %s, tilt %s, row %s' % (center, tilt, row))
        return center + np.tan(np.deg2rad(tilt)) * ((rows - 1) / 2 - row), tilt
