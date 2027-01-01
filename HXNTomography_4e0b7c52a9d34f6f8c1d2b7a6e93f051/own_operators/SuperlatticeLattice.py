"""Grain, lattice and its displacement field. The work is in superlattice.py."""
import os
import sys

import numpy as np
import tomviz.nodes


class Canceled(Exception):
    pass


class SuperlatticeLattice(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs['volume'], **parameters)
        except Canceled:
            print('SuperlatticeLattice: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, data, voxel=4.0, gray_low=45.0, gray_high=88.0, edge=0.0, multiple=2,
             save_dir='', plugin_dir=''):
        sys.path.insert(0, plugin_dir)
        import superlattice as S
        raw = np.asarray(data.active_scalars).transpose(2, 1, 0)
        spacing = np.array([float(s) for s in data.spacing])[::-1]
        print('Voxels %s nm (z, y, x), %s' % (np.round(spacing, 3).tolist(), raw.shape))
        b, V = S.bin_volume(raw, spacing, float(voxel))
        self._check()
        g = S.grain_mask(b, V, float(gray_low), float(gray_high))
        print('Grain: %.2f um^3 on a grid of %s' % (g.mean() * np.prod(np.array(b.shape) * V) / 1e9, b.shape))
        m = S.fine_mask(g, b.shape)
        d = S.flatten(b, m, V)
        self._check()
        F = S.Fourier(d, V)
        w, k = F.spots()
        cell, score = S.find_cell(w, k, float(edge))
        multiple = int(multiple)
        M, fit, total = S.refine(cell / multiple, w, k)
        R = np.linalg.inv(M).T
        edges = np.linalg.norm(R, axis=1)
        cos = [R[i] @ R[j] / edges[i] / edges[j] for i, j in ((1, 2), (0, 2), (0, 1))]
        print('Body-centered lattice: cell edge %.1f nm (%s), angles %s, nearest neighbors %.1f nm' % (
            edges.mean() / multiple, ', '.join('%.1f' % (e / multiple) for e in edges),
            ', '.join('%.1f' % a for a in np.degrees(np.arccos(cos))), edges.mean() / multiple * 3**0.5 / 2))
        print('%d of %d clear Fourier spots fit the repeating unit of %.1f nm' % (fit, total, edges.mean()))
        self._check()
        U, misfit = S.displacement(F, M, m, multiple, self._check)
        print('Bending followed; misfit of the lattice waves %s rad' % ', '.join('%.2f' % v for v in misfit))
        average = S.average_cell(d, m, V, M, U)
        np.savez(os.path.join(save_dir, 'lattice.npz'), M=M, U=U, zero=S.origin(average, multiple), multiple=multiple, grain=g,
                 average=average, shape=b.shape, V=V, Q=np.eye(3), low=np.zeros(3))
        out = data.empty_copy()
        top = b.max()
        out.set_scalars(data.active_name, np.asfortranarray(
            (np.round(b).astype(np.uint8) if raw.dtype == np.uint8 and top <= 255 else b).transpose(2, 1, 0)))
        out.active_name = data.active_name
        out.spacing = V[::-1].tolist()
        return {'volume': out}
