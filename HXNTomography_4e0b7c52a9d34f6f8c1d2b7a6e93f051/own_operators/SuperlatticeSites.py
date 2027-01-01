"""Every site of the lattice: filled or empty, and how the empty ones are ordered. The work is in superlattice.py."""
import os
import sys

import numpy as np
import tomviz.nodes


class Canceled(Exception):
    pass


class SuperlatticeSites(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs['volume'], **parameters)
        except Canceled:
            print('SuperlatticeSites: canceled')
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

    def _run(self, data, size=14.0, reach=14.0, threshold=0.0, filled=0.65, off=0.12, lattice_file='',
             save_dir='', code_dir='', plugin_dir=''):
        sys.path[:0] = [plugin_dir, code_dir]
        import json
        import bond_order as O
        import superlattice as S
        b, V, L = self._open(data, lattice_file)
        m = S.fine_mask(L['grain'], b.shape)
        d = S.flatten(b.astype(np.float32), m, V)
        self._check()
        s = S.find_sites(d, m, V, L, float(size), float(reach), float(threshold), float(filled), float(off),
                         self._check)
        net, table, place, test = S.networks(s)
        good, x = s['ordered'], s['filled']
        frame, weak = good & (net < 0), good & (net >= 0)
        r = {'threshold': s['threshold'], 'sites': int(good.sum()), 'filled': int(x[good].sum()),
             'share_filled': float(x[good].mean()), 'framework_sites': int(frame.sum()),
             'framework_filled': float(x[frame].mean()), 'network_sites': int(weak.sum()),
             'network_filled': float(x[weak].mean()) if weak.any() else None,
             'false_particles_at_empty_places': s['false_rate'],
             'particles_without_lattice': len(s['particles']), 'of_these_within_15nm_of_a_site': s['on_site'],
             'share_filled_by_sublattice': [[list(map(int, c)), round(float(f), 4)] for c, f in table],
             'network_test': test}
        print('Ordered region: %d sites, %d with a particle (%.1f %%)' % (r['sites'], r['filled'], 100 * r['share_filled']))
        print('Threshold %.2f; %.1f %% of places between the sites pass it' % (s['threshold'], 100 * s['false_rate']))
        print('Search without the lattice: %d particles, %.0f %% within 15 nm of a site' % (
            r['particles_without_lattice'], 100 * s['on_site']))
        if weak.any():
            print('Framework: %d sites, %.1f %% filled. Network sites: %d, %.1f %% filled' % (
                frame.sum(), 100 * x[frame].mean(), weak.sum(), 100 * x[weak].mean()))
        if 'agreement' in test:
            print('Judged by the neighbors alone: %.1f %% filled on the network that is full there, %.1f %% on the '
                  'empty one. Agreement %.3f, shuffled %.3f' % (100 * test['on_full'], 100 * test['on_empty'],
                                                                test['agreement'], test['agreement_shuffled']))
            n = 2 * s['multiple']
            kinds = {tuple(a): b for a, b in zip((s['q'][good] % (2 * n)).tolist(), net[good].tolist())}
            swapped = all(kinds.get(tuple((i + n) % (2 * n) if j == 0 else i for j, i in enumerate(a)), 1 - b) != b
                          for a, b in kinds.items() if b >= 0)
            edge = float(np.linalg.norm(np.linalg.inv(L['M']), axis=0).mean()) * (2 if swapped else 1)
            r['lattice_constant_nm'] = edge
            if swapped and test['agreement'] > 0.15:
                print('The networks change places from one cell to the next, so the structure with one network '
                      'empty has a lattice constant of %.1f nm' % edge)
        elif not weak.any():
            print('The vacancies are not ordered over this repeating unit')
        self._check()
        q = O.analyze(s['particles'], 'body-centered cubic', 0, 15.0, 50, 6, self._check)
        r.update(q4_median=float(np.nanmedian(q['q4'])), q6_median=float(np.nanmedian(q['q6'])))
        print('q4 %.3f, q6 %.3f (medians; perfect body-centered with 8 neighbors: 0.509, 0.629)' % (r['q4_median'], r['q6_median']))
        np.savez(os.path.join(save_dir, 'sites.npz'), r=s['r'], q=s['q'], filled=x, ordered=good, signal=s['signal'],
                 network=net, place=place, particles=s['particles'], particle_signal=s['particle_signal'],
                 threshold=s['threshold'], shape=b.shape)
        with open(os.path.join(save_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(r, f, indent=1)
        with open(os.path.join(save_dir, 'sites.csv'), 'w', encoding='utf-8') as f:
            f.write('z_nm,y_nm,x_nm,index_a,index_b,index_c,network,filled,signal\n')
            for p, i, k, v, a in zip(s['r'][good], s['q'][good], net[good], x[good], s['signal'][good]):
                f.write('%.1f,%.1f,%.1f,%d,%d,%d,%d,%d,%.3f\n' % (*p, *i, k + 1, v, a))
        with open(os.path.join(save_dir, 'particles.csv'), 'w', encoding='utf-8') as f:
            f.write('z_nm,y_nm,x_nm,signal,neighbors,q4,q6,match\n')
            for p, *v in zip(s['particles'], s['particle_signal'], q['neighbors'], q['q4'], q['q6'], q['match']):
                f.write('%.1f,%.1f,%.1f,%.3f,%d,%.4f,%.4f,%.4f\n' % (*p, *v))
        value = np.where(x, 1, 3) + (net >= 0)
        balls = S.paint(b.shape, V, s['r'][good], value[good], 9.0)
        out = data.empty_copy()
        out.set_scalars('Sites', np.asfortranarray(balls.transpose(2, 1, 0)))
        out.active_name = 'Sites'
        return {'sites': out}
