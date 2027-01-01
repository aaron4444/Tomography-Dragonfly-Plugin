"""Scattering curve of the volume and of the particle positions. The work is in superlattice.py."""
import os
import sys

import numpy as np
import tomviz.nodes


class Canceled(Exception):
    pass


class SuperlatticeSAXS(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs['volume'], **parameters)
        except Canceled:
            print('SuperlatticeSAXS: canceled')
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

    def _run(self, data, diameter=10.0, measured='', measured_unit=0, lattice_file='', sites_file='', save_dir='',
             plugin_dir=''):
        sys.path.insert(0, plugin_dir)
        import superlattice as S
        from scipy.signal import find_peaks
        b, V, L = self._open(data, lattice_file)
        if not os.path.isfile(sites_file):
            raise ValueError('No sites file: run 5.3 first')
        N = dict(np.load(sites_file))
        m = S.fine_mask(L['grain'], b.shape)
        F = S.Fourier(S.flatten(b.astype(np.float32), m, V), V)
        self._check()
        k, volume = F.radial()
        good, x = N['ordered'], N['filled']
        q, free = S.structure_factor(N['particles'])
        _, sites = S.structure_factor(N['r'][good & x])
        some = np.random.default_rng(0).permutation(np.flatnonzero(good))[:int((good & x).sum())]
        _, chance = S.structure_factor(N['r'][some])
        volume = np.interp(q, 2 * np.pi * k, volume, right=np.nan)
        table = np.stack([q, volume / np.nanmax(volume[20:]), free, free * S.sphere(q, float(diameter)), sites, chance], 1)
        names = ('q_1_per_nm,I_volume,S_particles,I_particles_with_form_factor,S_filled_sites,'
                 'S_same_vacancies_at_random_sites')
        np.savetxt(os.path.join(save_dir, 'saxs.csv'), table, '%.6g', ',', header=names, comments='')
        for name, y in (('volume', volume), ('particles', free), ('filled sites', sites), ('random vacancies', chance)):
            l = np.log(np.convolve(y, np.ones(3) / 3, 'same'))[15:280]
            p = find_peaks(l, prominence=0.06)[0]
            print('Peaks of the %s (1/nm): %s' % (name, ', '.join('%.4f' % v for v in q[15:280][p])))
        self._plot(os.path.join(save_dir, 'saxs.png'), q, volume, sites, chance, S.sphere(q, float(diameter)),
                   measured, int(measured_unit))
        p = np.log10(np.abs(F.F)**2 + 1)
        whole = np.concatenate([p[::-1, ::-1, :0:-1], p], 2).astype(np.float32)
        out = data.empty_copy()
        out.set_scalars('log10 I(k)', np.asfortranarray(whole.transpose(2, 1, 0)))
        out.active_name = 'log10 I(k)'
        out.spacing = (1000 * F.step[::-1]).tolist()
        return {'kspace': out}

    def _plot(self, path, q, volume, sites, chance, form, measured, unit):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        use = (q > 0.028) & (q < 0.30)
        smooth = lambda y: np.convolve(y, np.ones(3) / 3, 'same')[use]
        curves = [('filled sites found', smooth(sites * form), '#257de0'),
                  ('simulated: same vacancies, random sites', smooth(chance * form), '#f47230')]
        if measured:
            for sep in (None, ',', ';'):
                try:
                    t = np.genfromtxt(measured, delimiter=sep)
                    t = t[np.isfinite(t[:, :2]).all(1)]
                    break
                except (ValueError, IndexError):
                    t = np.empty((0, 2))
            if len(t) < 5:
                raise ValueError('No two columns of numbers in %s' % measured)
            x, order = t[:, 0] * (10 if unit else 1), None
            order = np.argsort(x)
            y = np.interp(q[use], x[order], t[order, 1], left=np.nan, right=np.nan)
            curves.append(('measured SAXS', y, '#191919'))
        f, a = plt.subplots(figsize=(9, 5.5))
        near = np.abs(q[use] - 0.134) < 0.012    # curves are scaled to the same height here
        for name, y, color in curves:
            a.semilogy(q[use], y / np.nanmax(y[near]), color=color, lw=2, label=name)
        a.set_xlabel('q (1/nm)')
        a.set_ylabel('intensity, scaled at 0.134 1/nm')
        a.legend(frameon=False)
        a.spines[['top', 'right']].set_visible(False)
        f.tight_layout()
        f.savefig(path, dpi=150)
