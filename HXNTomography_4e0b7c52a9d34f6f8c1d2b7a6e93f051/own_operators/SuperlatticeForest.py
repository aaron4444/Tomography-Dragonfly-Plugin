"""Random forest for particles, matrix and pores. The work is in superlattice.py."""
import os
import sys

import numpy as np
import tomviz.nodes


class Canceled(Exception):
    pass


class SuperlatticeForest(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs['volume'], **parameters)
        except Canceled:
            print('SuperlatticeForest: canceled')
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

    def _run(self, data, size=14.0, smallest=12, samples=40000, trees=60, seed=0, lattice_file='', sites_file='',
             save_dir='', code_dir='', plugin_dir=''):
        sys.path.insert(0, code_dir)            # superlattice.py needs cupy, which is not in this environment
        import json
        import fast_segmentation as F
        from scipy import ndimage as ndi
        from scipy.spatial import cKDTree
        b, V, L = self._open(data, lattice_file)
        if not os.path.isfile(sites_file):
            raise ValueError('No sites file: run 5.3 first')
        if V.max() / V.min() > 1.01:
            raise ValueError('The voxels must be cubic: use the volume of 5.2')
        N, h = dict(np.load(sites_file)), float(V.mean())
        good, x = N['ordered'], N['filled']
        # Only the part around the ordered sites: the GPU filters take less than 2^31 voxels
        sites = N['r'][good] / h
        first = np.maximum(sites.min(0) - 110 / h, 0).astype(int)
        last = np.minimum(sites.max(0) + 110 / h, b.shape).astype(int)
        part, whole = tuple(slice(i, j) for i, j in zip(first, last)), b.shape
        b = b[part]
        n = b.shape
        if b.size > 1.6e9:
            raise ValueError('Too large (%s voxels): use larger voxels in 5.2' % (n,))
        r, points = N['r'] - first * h, N['particles'] - first * h
        block = np.ones([k // 4 + 1 for k in n], bool)
        block[tuple(np.round(r[good] / h / 4).astype(int).T)] = False
        inside = np.kron(ndi.distance_transform_edt(block) * 4 * h < 70, np.ones((4, 4, 4), bool))[:n[0], :n[1], :n[2]]
        v = b.astype(np.float32)
        gray, sd = np.median(v[inside][::50]), v[inside][::50].std()

        def blur(v, width):
            """Gaussian filter in blocks, for volumes larger than the memory of the GPU."""
            edge, new = int(3 * width) + 2, np.empty(v.shape, np.float32)
            for i in range(0, len(v), 128):
                self._check()
                a = max(0, i - edge)
                new[i:i + 128] = F.gauss(F.tensor(v[a:i + 128 + edge]), width)[i - a:i - a + 128].cpu().numpy()
            return new
        t = np.clip((v - blur(np.minimum(v, gray + 15 * sd), 48 / h)) / (4 * sd), -2, 3).astype(np.float32)
        del v
        smooth = blur(t, 6 / h)

        def distance(points):
            far = np.ones(n, bool)
            far[tuple(np.clip(np.round(points / h).astype(int), 0, np.array(n) - 1).T)] = False
            return ndi.distance_transform_edt(far).astype(np.float32) * h
        away = distance(points) > 18
        labels = np.zeros(n, np.uint8)
        labels[inside & away & (smooth > -0.15)] = 1
        labels[inside & away & (smooth < -0.35)] = 3
        sure = points[N['particle_signal'] > 1.35 * float(N['threshold'])]
        labels[inside & (distance(sure) <= 5.7)] = 2
        del away, smooth
        half = n[1] // 2
        # Training block: this half, and of it the middle slices, at most 300 million voxels
        deep = min(n[0], max(64, int(3e8 / half / n[2])))
        top = (n[0] - deep) // 2
        block = np.s_[top:top + deep, :half]
        filters = float(size) / h
        forest, count = F.train_forest(F.tensor(t[block]), labels[block].copy(), filters, int(samples), int(trees), int(seed), self._check)
        print('Training voxels: %s (1 matrix, 2 particle, 3 pore)' % count)
        out = np.zeros(n, np.uint8)
        for i in range(0, n[0], 64):
            self._check()
            a, e = max(0, i - 16), min(n[0], i + 80)
            share = F.apply_forest(forest, F.tensor(t[a:e]), filters, self._check)[:, i - a:i - a + min(64, n[0] - i)]
            out[i:i + 64] = np.asarray(forest.classes)[share.argmax(0)]
        out[~inside] = 0
        number, k = ndi.label(out == 2)
        voxels = np.bincount(number.ravel())
        out[(out == 2) & (voxels < int(smallest))[number]] = 1
        keep = np.flatnonzero(voxels[1:] >= int(smallest)) + 1
        centers = np.array(ndi.center_of_mass(out == 2, number, keep)) * h
        hit = cKDTree(centers).query(r[good])[0] < 16
        test = r[good][:, 1] / h > half + 10
        result = {'particles': len(keep), 'training_voxels': {str(a): int(c) for a, c in count.items()},
                  'agrees_with_sites_on_test_half': float((hit == x[good])[test].mean()),
                  'sites_filled_forest': float(hit[test].mean()), 'sites_filled_5.3': float(x[good][test].mean()),
                  'volume_shares': {str(c): float((out[inside] == c).mean()) for c in (1, 2, 3)}}
        print('%d particles. On the half that was not used for training, %.1f %% of the sites agree with 5.3' % (
            len(keep), 100 * result['agrees_with_sites_on_test_half']))
        forest.save(os.path.join(save_dir, 'forest.npz'))
        with open(os.path.join(save_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=1)
        full = np.zeros(whole, np.uint8)
        full[part] = out
        new = data.empty_copy()
        new.set_scalars('Classes', np.asfortranarray(full.transpose(2, 1, 0)))
        new.active_name = 'Classes'
        return {'classes': new}
