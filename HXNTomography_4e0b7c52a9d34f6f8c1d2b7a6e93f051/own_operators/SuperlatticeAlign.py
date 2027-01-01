"""Turn the volume onto the lattice axes. The work is in superlattice.py."""
import os
import sys

import numpy as np
import tomviz.nodes


class Canceled(Exception):
    pass


class SuperlatticeAlign(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs['volume'], **parameters)
        except Canceled:
            print('SuperlatticeAlign: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _open(self, data, lattice_file):
        if not os.path.isfile(lattice_file):
            raise ValueError('No lattice file: run 5.1 first, and go on with the volume it gives')
        L = dict(np.load(lattice_file))
        b = np.asarray(data.active_scalars).transpose(2, 1, 0)
        if b.shape != tuple(L['shape']):
            raise ValueError('The lattice file belongs to a volume of %s voxels (z, y, x), this one has %s'
                             % (tuple(L['shape']), b.shape))
        return b, L['V'], L

    def _run(self, data, voxel=4.0, lattice_file='', save_dir='', plugin_dir=''):
        sys.path.insert(0, plugin_dir)
        import superlattice as S
        from scipy.ndimage import map_coordinates, zoom
        b, V, L = self._open(data, lattice_file)
        step, Q, g = float(voxel), S.lattice_axes(L['M']), L['grain']
        scale = (np.array(b.shape) - 1) * V / (np.array(g.shape) - 1)
        at = np.argwhere(g) * scale @ Q.T
        low = at.min(0) - 40
        n = np.ceil((at.max(0) + 40 - low) / step).astype(int)
        new, = S.rotate([b], V, Q, low, tuple(n), step)
        self._check()
        W = np.full(3, step)
        # The same lattice, seen from the turned volume
        shape = [(k + c - 1) // c for k, c in zip(n, S.COARSE)]
        grid = np.stack(np.meshgrid(*[np.linspace(0, k - 1, s) * step for k, s in zip(n, shape)], indexing='ij'), -1)
        r = (grid + low) @ Q
        grain = map_coordinates(g.astype(np.float32), np.moveaxis(r / scale, -1, 0), order=1) > 0.5
        grid = np.stack(np.meshgrid(*[np.arange(k) / k * m * step for k, m in zip(S.GRID, n)], indexing='ij'), -1)
        r = (grid + low) @ Q / V * np.array(S.GRID) / b.shape
        U = np.stack([map_coordinates(u, np.moveaxis(r, -1, 0), order=1, mode='nearest') for u in L['U']])
        M = L['M'] @ Q.T
        np.savez(os.path.join(save_dir, 'lattice.npz'), M=M, U=U, zero=L['zero'] - M @ low, multiple=L['multiple'],
                 grain=grain, average=L['average'], shape=new.shape, V=W, Q=Q, low=low)
        print('Turned; the lattice axes are now z, y and x. Rows: old (z, y, x) direction of each\n%s' % np.round(Q, 4))
        print('New grid %s, %.3g nm voxels' % (new.shape, step))
        out = data.empty_copy()
        if b.dtype == np.uint8:
            new = np.clip(np.round(new), 0, 255).astype(np.uint8)
        out.set_scalars(data.active_name, np.asfortranarray(new.transpose(2, 1, 0)))
        out.active_name = data.active_name
        out.spacing = [step] * 3
        return {'volume': out}
