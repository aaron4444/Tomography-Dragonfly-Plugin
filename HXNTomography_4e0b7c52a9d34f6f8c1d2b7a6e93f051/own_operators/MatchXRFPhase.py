"""Put element maps and the ptychography phase of the same scans on one grid, so that all later
steps move them together.

The shift between them is measured for every tilt with the matching of FuseModalities
(tomo_recon/fuse_modalities.py). Every image is resampled only once.
"""
import os
import sys

import numpy as np
import tomviz.nodes
from scipy.ndimage import gaussian_filter, map_coordinates


class Canceled(Exception):
    pass


def resample(frame, pixel, shape, target, shift=(0, 0)):
    """Frame on a grid of this shape and pixel size, with the centers `shift` (nm) apart.

    What was not measured stays exactly 0, which is how the other operators recognize it."""
    ratio = np.asarray(target, float) / np.asarray(pixel, float)
    places = [(np.arange(n) - (n - 1) / 2) * r + (m - 1) / 2 - s / p
              for n, r, m, s, p in zip(shape, ratio, frame.shape, shift, pixel)]
    grid = np.meshgrid(*places, indexing='ij')
    measured = (frame != 0).astype(np.float32)
    smooth = gaussian_filter(frame, np.maximum(0.45 * (ratio - 1), 0))      # against aliasing
    out = map_coordinates(smooth, grid, order=3, mode='nearest', output=np.float32)
    if frame.min() >= 0:
        out = np.maximum(out, 0)
    inside = np.all([(g >= -0.01) & (g <= m - 0.99) for g, m in zip(grid, frame.shape)], axis=0)
    if measured.mean() < 0.999 and frame.min() < 0:      # phase; empty pixels of a map are counts
        inside &= map_coordinates(measured, grid, order=1, mode='nearest') > 0.99
    return np.where(inside, out, 0)


class MatchXRFPhase(tomviz.nodes.TransformNode):
    def transform(self, inputs, **parameters):
        try:
            return self._run(inputs, **parameters)
        except Canceled:
            print('MatchXRFPhase: canceled')
            return None

    def _check(self):
        if self.canceled:
            raise Canceled

    def _run(self, inputs, pixel=0, correct_shift=True, max_shift=10.0, remove_failed=True,
             code_dir=''):
        if not os.path.isdir(code_dir):
            raise ValueError('Folder tomo_recon not found: %s' % code_dir)
        sys.path.insert(0, code_dir)
        import fuse_modalities as F
        import fusion_common as C
        maps, image = inputs['volume'], inputs['phase']
        phase_name = C.guide_name(image, 'phase') or image.active_name
        if C.guide_name(maps, 'phase'):
            raise ValueError('The chosen dataset, or one along with it, is a phase. Choose an '
                             'element map there, and the phase as the second input.')
        pairs = C.match_angles(maps, image)
        if pairs is None:
            raise ValueError('Both inputs need tilt angles')
        if len(pairs) < 6:
            raise ValueError('Only %d tilts are in both inputs' % len(pairs))
        mine, theirs = C.spacing(maps), C.spacing(image)
        C.same_unit(mine, theirs, 'The phase')
        C.same_unit(theirs, mine, 'The element map')
        first, second = [p[0] for p in pairs], [p[1] for p in pairs]
        phase = C.frames(image.scalars(phase_name), second)
        names = maps.scalars_names
        shape = maps.active_scalars.shape[:2]
        self.progress.maximum = 100

        keep = np.ones(len(pairs), bool)
        shifts, sign = np.zeros((len(pairs), 2)), 1
        if correct_shift:
            used = F.element_names(names) or [maps.active_name]
            data = np.stack([np.maximum(C.frames(maps.scalars(n), first), 0) for n in used])
            coarse, mask = F.resample_phase(phase, theirs, shape, mine)
            if mask.mean() < 0.2:
                raise ValueError('The phase covers only %.0f%% of the maps: check the pixel sizes '
                                 '(maps %g nm, phase %g nm)' % (100 * mask.mean(), mine[0], theirs[0]))
            self.progress.message = 'Finding the shifts'
            found, _ = F.match(data, coarse, mask, float(max_shift), check=self._check)
            shifts, sign = found.shifts, found.sign
            keep[found.failed] = False
            size = np.abs(shifts[keep])
            print('MatchXRFPhase: the phase was moved by %.1f pixels of the maps (median), %.1f '
                  '(largest); correlation %.2f' % (np.median(size.max(1)), size.max(),
                                                   np.median(found.correlation[keep])))
            if sign < 0:
                print('  The sign of the phase was changed: material is now positive')
            if (size.max(1) >= float(max_shift) - 0.5).any():
                print('  WARNING: %d tilts reached the largest shift' %
                      (size.max(1) >= float(max_shift) - 0.5).sum())
            if not keep.all():
                angles = np.asarray(maps.tilt_angles, float)[first][~keep]
                print('  The phase does not look like the maps at %s degrees: %s' % (
                    ', '.join('%g' % a for a in angles),
                    'left out' if remove_failed else 'kept, NOT corrected for its shift'))
                shifts[~keep] = 0
        if len(pairs) < maps.active_scalars.shape[2]:
            print('  %d maps have no phase at the same angle and are left out'
                  % (maps.active_scalars.shape[2] - len(pairs)))
        if not remove_failed:
            keep[:] = True
        # The common field of view, so that every pixel is measured in both.
        target = mine if int(pixel) == 1 else [min(a, b) for a, b in zip(mine, theirs)]
        field = [min(n * a, m * b) for n, a, m, b in zip(shape, mine, phase.shape[1:], theirs)]
        grid = [int(f / t + 1e-3) for f, t in zip(field, target)]
        print('  Both are now %d x %d pixels of %.4g nm (maps before: %d x %d of %.4g, phase: '
              '%d x %d of %.4g)' % (*grid, target[0], *shape, mine[0], *phase.shape[1:], theirs[0]))

        out = maps.empty_copy()
        chosen = np.flatnonzero(keep)
        for i, name in enumerate(names):
            self._check()
            stack = C.frames(maps.scalars(name), [first[k] for k in chosen])
            out.set_scalars(name, np.asfortranarray(np.stack(
                [resample(f, mine, grid, target) for f in stack], 2)))
            self.progress.value = 40 + 50 * (i + 1) // len(names)
        self._check()
        out.set_scalars(phase_name, np.asfortranarray(np.stack(
            [resample(sign * phase[k], theirs, grid, target, shifts[k] * mine) for k in chosen], 2)))
        out.active_name = maps.active_name
        out.tilt_angles = np.asarray(maps.tilt_angles, float)[[first[k] for k in chosen]]
        out.spacing = [target[0], target[1], (maps.spacing or [1, 1, 1])[2]]
        return {'volume': out}
