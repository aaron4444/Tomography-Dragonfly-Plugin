"""Lattice, vacancies and scattering of particle superlattices in volumes from FIB-SEM.

Used by the operators 5.1 to 5.5. Arrays are (z, y, x), z across the slices; lengths are in nm and
k in 1/nm (q = 2 pi k). The particles sit on a body-centered lattice. Ordered vacancies make the
repeating unit larger: M holds a*, b*, c* (rows) of a cell `multiple` times the body-centered one.
"""
import itertools

import cupy as cp
import cupyx.scipy.ndimage as cn
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

COARSE = (2, 4, 4)                       # the grain mask is kept on this coarser grid
GRID = (64, 80, 120)                     # the displacement field is kept on this grid
LIMIT = 0.06                             # largest |k| that is used


def _nothing():
    pass


# ---- grain ------------------------------------------------------------------------------

def bin_volume(v, spacing, voxel):
    """Mean over whole voxels, to about this voxel size. Returns (volume, spacing)."""
    f = [max(1, int(round(voxel / s))) for s in spacing]
    n = [k // i for k, i in zip(v.shape, f)]
    out = np.empty(n, np.float32)
    for i in range(n[0]):
        a = cp.asarray(np.asarray(v[i * f[0]:(i + 1) * f[0], :n[1] * f[1], :n[2] * f[2]]), cp.float32)
        out[i] = a.reshape(f[0], n[1], f[1], n[2], f[2]).mean((0, 2, 4)).get()
    return out, np.array([s * i for s, i in zip(spacing, f)])


def grain_mask(b, V, low, high):
    """Largest piece whose gray value, averaged over 32 nm, is between low and high."""
    c = np.stack([cn.gaussian_filter(cp.asarray(a), (32 / V[1], 32 / V[2]))[::COARSE[1], ::COARSE[2]].get()
                  for a in b[::COARSE[0]]])
    ok = (c > low) & (c < high)
    label, n = ndi.label(ndi.binary_erosion(ok, iterations=4))
    if not n:
        raise ValueError('No grain between the gray values %g and %g' % (low, high))
    size = np.bincount(label.ravel())
    size[0] = 0
    g = ndi.binary_dilation(label == size.argmax(), iterations=3) & ok
    g = ndi.binary_closing(np.pad(g, 6), iterations=5)[6:-6, 6:-6, 6:-6]
    return ndi.binary_fill_holes(g)


def fine_mask(g, shape):
    """Mask on the full grid, 0 to 1 with a soft border."""
    G = cp.asarray(ndi.gaussian_filter(ndi.binary_erosion(g, iterations=2).astype(np.float32), 1.2))
    at = [cp.linspace(0, m - 1, n) for m, n in zip(g.shape, shape)]
    y, x = cp.meshgrid(at[1], at[2], indexing='ij')
    out = np.empty(shape, np.float32)
    for i in range(shape[0]):
        out[i] = cn.map_coordinates(G, cp.stack([cp.full(y.shape, at[0][i]), y, x]), order=1).get()
    return out


def flatten(b, m, V):
    """Particles on a background of zero: slow changes removed, pores and dirt limited."""
    def smooth(a):
        s = 36.0
        for i, q in enumerate(a):
            a[i] = cn.gaussian_filter(cp.asarray(q), (s / V[1], s / V[2])).get()
        return ndi.gaussian_filter1d(a, s / V[0], axis=0, output=np.float32)
    inside = m > 0.02
    h = smooth(np.where(inside, b, 0).astype(np.float32))
    h /= np.maximum(smooth(inside.astype(np.float32)), 1e-3)
    np.subtract(b, h, out=h)
    h[~inside] = 0
    sd = h[m > 0.9].std()
    np.clip(h, -sd, 6 * sd, out=h)
    h -= np.float32(np.average(h[::3], weights=m[::3]))
    h *= m
    return h


# ---- k-space ----------------------------------------------------------------------------

class Fourier:
    """Fourier transform for |k| < LIMIT; the last axis has only k >= 0."""
    def __init__(self, d, V):
        n, h = d.shape, [int(LIMIT * s * v) for s, v in zip(d.shape, V)]
        h = [min(a, s // 2 - 1) for a, s in zip(h, n)]
        t = np.empty((n[0], 2 * h[1] + 1, h[2] + 1), np.complex64)
        for i in range(n[0]):
            f = cp.fft.fft(cp.fft.rfft(cp.asarray(d[i]), axis=1)[:, :h[2] + 1], axis=0)
            t[i] = cp.concatenate([f[-h[1]:], f[:h[1] + 1]]).get()
        self.F = np.empty((2 * h[0] + 1,) + t.shape[1:], np.complex64)
        for j in range(t.shape[1]):
            f = cp.fft.fft(cp.asarray(t[:, j]), axis=0)
            self.F[:, j] = cp.concatenate([f[-h[0]:], f[:h[0] + 1]]).get()
        self.step = 1 / (np.array(n) * V)
        self.k = [np.arange(-h[0], h[0] + 1) * self.step[0], np.arange(-h[1], h[1] + 1) * self.step[1],
                  np.arange(h[2] + 1) * self.step[2]]
        self.half, self.size = h, np.array(n) * V

    def radial(self, width=0.0002):
        p = np.abs(self.F)**2
        r = np.sqrt(self.k[0][:, None, None]**2 + self.k[1][None, :, None]**2 + self.k[2][None, None]**2)
        i = (r / width).astype(int).ravel()
        n = int(min(self.k[0][-1], self.k[1][-1], self.k[2][-1]) / width)
        ok = i < n
        return ((np.arange(n) + 0.5) * width,
                np.bincount(i[ok], p.ravel()[ok], n) / np.maximum(np.bincount(i[ok], minlength=n), 1))

    def spots(self, weakest=2.2):
        """(strength above the surroundings, k), strongest first. Leaves out the streaks along
        the slicing direction."""
        p = cp.asarray(np.abs(self.F)**2, cp.float32)
        K = cp.stack(cp.meshgrid(*[cp.asarray(q, cp.float32) for q in self.k], indexing='ij'))
        s = cn.gaussian_filter(p, tuple(0.00040 / self.step))
        odd = [int(q) // 2 * 2 + 1 for q in 0.0018 / self.step]
        ground = cn.median_filter(s[::2, ::2, ::2], size=tuple(odd))
        ground = cn.zoom(ground, [a / b for a, b in zip(s.shape, ground.shape)], order=1)
        w = s / ground
        r, side = cp.sqrt((K**2).sum(0)), cp.sqrt(K[1]**2 + K[2]**2)
        ok = (r > 0.005) & (r < 0.055) & (side > 0.0025) & (cp.abs(K[1]) > 0.0004)
        size = tuple(int(q) // 2 * 2 + 1 for q in 0.0027 / self.step)
        at = cp.argwhere((w == cn.maximum_filter(w, size=size)) & ok & (w > weakest)).get()
        w = w.get()[tuple(at.T)]
        k = np.stack([q[i] for q, i in zip(self.k, at.T)], 1)
        out = []
        for i in np.argsort(-w):
            v = k[i]
            if all(min(np.linalg.norm(v - o), np.linalg.norm(v + o)) > 0.0012 for _, o in out):
                out.append((w[i], v))
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def wave(self, g, sigma=0.0011):
        """Strength and phase of the lattice wave g everywhere, on GRID."""
        g = np.asarray(g, float)
        if g[2] < 0:
            return self.wave(-g, sigma).conj()
        c, hw = np.round(g / self.step).astype(int), np.ceil(3.2 * sigma / self.step).astype(int)
        at = [np.arange(c[i] - hw[i], c[i] + hw[i] + 1) for i in range(3)]

        def part(i0, i1, i2):
            out = np.zeros((len(i0), len(i1), len(i2)), np.complex64)
            a, b = np.abs(i0) <= self.half[0], np.abs(i1) <= self.half[1]
            e = i2 <= self.half[2]
            out[np.ix_(a, b, e)] = self.F[np.ix_(i0[a] + self.half[0], i1[b] + self.half[1], i2[e])]
            return out
        box, neg = np.zeros([len(q) for q in at], np.complex64), at[2] < 0
        box[:, :, ~neg] = part(at[0], at[1], at[2][~neg])
        if neg.any():
            box[:, :, neg] = part(-at[0], -at[1], -at[2][neg]).conj()
        G = np.zeros(GRID, np.complex64)
        for i in range(3):
            shape = [-1 if j == i else 1 for j in range(3)]
            box *= np.exp(-(at[i] * self.step[i] - g[i])**2 / 2 / sigma**2).reshape(shape)
        G[np.ix_(*[(at[i] - c[i]) % GRID[i] for i in range(3)])] = box
        A = np.fft.ifftn(G)
        for i in range(3):
            shape = [-1 if j == i else 1 for j in range(3)]
            x = np.arange(GRID[i]) / GRID[i] * self.size[i]
            A = A * np.exp(2j * np.pi * (c[i] * self.step[i] - g[i]) * x).reshape(shape)
        return A


# ---- lattice ----------------------------------------------------------------------------

def find_cell(w, k, edge=0.0):
    """Reciprocal axes of the body-centered cell that explains the strong spots. w, k: spots.
    edge: cell edge in nm, if known."""
    top = np.argsort(-w)[:24]
    k, w = np.concatenate([k[top], -k[top]]), np.concatenate([w[top]] * 2)
    r = np.linalg.norm(k, axis=1)
    best = (0, None)
    for i, j, l in itertools.combinations(range(len(k)), 3):
        q = r[[i, j, l]]
        if q.max() / q.min() > 1.07 or (edge and abs(2 / q.mean() / edge - 1) > 0.1):
            continue
        T = k[[i, j, l]]
        c = np.abs(T @ T.T / np.outer(q, q) - np.eye(3)).max()
        if c > 0.08 or np.linalg.det(T) < 0:
            continue
        m = T / 2                        # the three are 200, 020 and 002
        h = k @ np.linalg.inv(m)
        n = np.round(h)
        fits = (np.abs(h - n).max(1) < 0.12) & (n.sum(1) % 2 == 0) & (np.abs(n).sum(1) > 0)
        # A cell that is too large explains everything, so spots that should be there count, too.
        need = [v for v in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, v)) == 2]
        seen = np.mean([(np.linalg.norm(k - np.array(v) @ m, axis=1) < 0.06 * q.mean()).any()
                        for v in need])
        score = np.log(w[fits]).sum() / np.log(w).sum() * seen
        if score > best[0]:
            best = (score, m)
    if best[1] is None or best[0] < 0.35:
        raise ValueError('The Fourier spots do not fit a body-centered lattice')
    return best[1], best[0]


def refine(M, w, k, weakest=8):
    for _ in range(6):
        n = np.round(k @ np.linalg.inv(M))
        use = (np.linalg.norm(k - n @ M, axis=1) < 0.0009) & (w > weakest)
        M = np.linalg.lstsq(n[use] * w[use, None]**0.5, k[use] * w[use, None]**0.5, rcond=None)[0]
    good = w > weakest
    return M, int((good & (np.linalg.norm(k - np.round(k @ np.linalg.inv(M)) @ M, axis=1) < 0.0009)).sum()), int(good.sum())


def displacement(fourier, M, m, multiple, check=_nothing):
    """How far the lattice is shifted at each place, in cells: (3,) + GRID. Also the misfit of
    the waves in radians."""
    from skimage.restoration import unwrap_phase
    G = ndi.zoom(m[::4, ::6, ::6], [g / s for g, s in zip(GRID, m[::4, ::6, ::6].shape)], order=1)
    inside = G > 0.6
    X, Y, W = [], [], []
    for h in ((1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1), (2, 0, 0), (0, 2, 0), (0, 0, 2)):
        check()
        h = np.array(h) * multiple
        g = h @ M
        if np.hypot(g[1], g[2]) < 0.003:             # on the streak of the slices
            continue
        A = fourier.wave(g)
        phase = np.ma.array(np.angle(A), mask=~inside)
        Y.append(unwrap_phase(phase, rng=0).filled(0)[inside])
        a = np.abs(A)[inside]
        W.append(np.clip(a / np.median(a), 0, 2)**2)
        X.append(h)
    X, Y, W = np.array(X, float), np.array(Y), np.array(W)
    c, T = Y.mean(1), np.einsum('in,ij,il->njl', W, X, X) + 1e-6 * np.eye(3)
    for _ in range(30):
        u = np.linalg.solve(T, np.einsum('in,ij,in->nj', W, X, (c[:, None] - Y) / 2 / np.pi)[..., None])[..., 0].T
        c = ((Y + 2 * np.pi * X @ u) * W).sum(1) / W.sum(1)
    misfit = np.sqrt(((Y + 2 * np.pi * X @ u - c[:, None])**2 * W).sum(1) / W.sum(1))
    U = np.zeros((3,) + GRID)
    near = ndi.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    for i in range(3):
        U[i][inside] = u[i]
        U[i] = ndi.gaussian_filter(U[i][tuple(near)], 0.7)
    return U, misfit


def average_cell(d, m, V, M, U, bins=48):
    """The volume folded into one cell, which follows the displacement."""
    n = d.shape
    total, count = cp.zeros(bins**3), cp.zeros(bins**3)
    Mc, Uc = cp.asarray(M), cp.asarray(U, cp.float32)
    y, x = cp.meshgrid(cp.arange(n[1]), cp.arange(n[2]), indexing='ij')
    for i in range(n[0]):
        w = cp.asarray(m[i]) > 0.9
        if not int(w.sum()):
            continue
        a, b = y[w], x[w]
        f = Mc @ cp.stack([cp.full(a.shape, i * V[0]), a * V[1], b * V[2]])
        q = cp.stack([cp.full(a.shape, i * GRID[0] / n[0]), a * GRID[1] / n[1], b * GRID[2] / n[2]])
        f -= cp.stack([cn.map_coordinates(Uc[j], q, order=1, mode='nearest') for j in range(3)])
        j = cp.floor((f % 1) * bins).astype(int) % bins
        j = (j[0] * bins + j[1]) * bins + j[2]
        total += cp.bincount(j, cp.asarray(d[i])[w], minlength=bins**3)
        count += cp.bincount(j, minlength=bins**3)
    return (total / count).reshape((bins,) * 3).get()


def basis(multiple):
    """Sites of the body-centered lattice in the larger cell, and the places in between, both in
    steps of half a body-centered cell."""
    every = np.array(list(itertools.product(range(2 * multiple), repeat=3)))
    same = (every % 2 == every[:, :1] % 2).all(1)
    return every[same], every[~same]


def origin(cell, multiple):
    """Shift that puts the brightest places of the average cell on the sites."""
    n = cell.shape[0]
    s = ndi.gaussian_filter(cell, 1.0, mode='wrap')
    step = n // (2 * multiple)
    total = sum(np.roll(s, tuple(-b * step), (0, 1, 2)) for b in basis(multiple)[0])
    return (np.array(np.unravel_index(total[:step, :step, :step].argmax(), (step,) * 3)) + 0.5) / n


# ---- sites ------------------------------------------------------------------------------

def match_filter(d, V, size):
    """Large where there is a bright particle of this size (width at half height)."""
    s = size / 2.355
    f = ndi.gaussian_filter(d, s / V, truncate=3)
    f -= ndi.gaussian_filter(d, 2.33 * s / V, truncate=3)
    return f


def place(units, M, U, zero, shape, V, multiple, mask):
    """Places with these units (steps of half a cell) inside the mask: (index q, position)."""
    Mi, size = np.linalg.inv(M), np.array(shape) * V
    corners = np.array(list(itertools.product((0, 1), repeat=3))) * size @ M.T - zero
    lo, hi = np.floor(corners.min(0)).astype(int) - 1, np.ceil(corners.max(0)).astype(int) + 1
    cells = np.array(list(itertools.product(*[range(a, b + 1) for a, b in zip(lo, hi)])))
    q = (cells[:, None] * 2 * multiple + units[None]).reshape(-1, 3)
    t = q / (2 * multiple) + zero
    r = t @ Mi.T
    ok = ((r > -100) & (r < size + 100)).all(1)
    q, t, r = q[ok], t[ok], r[ok]
    for _ in range(8):
        at = (r / V * np.array(GRID) / shape).T
        r = (t + np.stack([ndi.map_coordinates(u, at, order=1, mode='nearest') for u in U], 1)) @ Mi.T
    i = np.round(r / V).astype(int)
    ok = ((i >= 4) & (i < np.array(shape) - 4)).all(1)
    q, r, i = q[ok], r[ok], i[ok]
    ok = mask[tuple(i.T)] > 0.92
    return q[ok], r[ok]


def strongest(f, V, r, reach):
    """Largest filter value within reach of each place, and where it is."""
    w = np.ceil(reach / V).astype(int)
    off = np.array([q for q in itertools.product(*[range(-a, a + 1) for a in w])
                    if np.linalg.norm(q * V) <= reach])
    i = np.clip(np.round(r / V).astype(int)[:, None] + off[None], 0, np.array(f.shape) - 1)
    v = f[i[..., 0], i[..., 1], i[..., 2]]
    j = v.argmax(1)
    return v.max(1), i[np.arange(len(i)), j] * V


def valley(v):
    """Threshold between the two groups, empty and filled."""
    h, e = np.histogram(v, np.linspace(*np.percentile(v, (0.1, 99.9)), 81))
    h, c = ndi.gaussian_filter1d(h.astype(float), 2), (e[1:] + e[:-1]) / 2
    top = h.argmax()
    p = [i for i in range(1, 79) if h[i] >= max(h[i - 1], h[i + 1]) and h[i] > 0.05 * h.max() and abs(c[i] - c[top]) > 0.25 * (c[-1] - c[0])]
    if not p:
        raise ValueError('The sites do not separate into empty and filled ones. Enter a threshold.')
    other = max(p, key=lambda i: h[i])
    a, b = sorted((top, other))
    return float(c[a + h[a:b + 1].argmin()])


def find_sites(d, mask, V, L, size=14.0, reach=14.0, threshold=0.0, filled=0.65, off=0.12, check=_nothing):
    """Every site of the lattice L (a dict from 5.1), if it is filled, and the particles that a
    search without the lattice finds."""
    multiple, shape = int(L['multiple']), d.shape
    f = match_filter(d, V, size)
    check()
    on, between = basis(multiple)
    q, r = place(on, L['M'], L['U'], L['zero'], shape, V, multiple, mask)
    v, p = strongest(f, V, r, reach)
    strong = v > np.percentile(v, 70)
    shift = np.median((p - r)[strong], 0)
    r = r + shift
    v, p = strongest(f, V, r, reach)
    cq, cr = place(between, L['M'], L['U'], L['zero'], shape, V, multiple, mask)
    cr = cr + shift
    cv, _ = strongest(f, V, cr, reach)
    check()
    tree, radius = cKDTree(r), 120.0
    cut = threshold
    if not cut:                          # first a rough region, then the threshold inside it
        rough = np.percentile(cv, 90)
        near = tree.query_ball_point(r, radius, workers=-1)
        local = np.array([(v[i] > rough).mean() for i in near])
        cut = valley(v[local > 0.6])
    x = v > cut
    local = np.array([x[i].mean() for i in tree.query_ball_point(r, radius, workers=-1)])
    cx = cv > cut
    wrong = np.array([cx[i].mean() if len(i) else 1 for i in
                      cKDTree(cr).query_ball_point(r, radius, workers=-1)])
    ordered = (local > filled) & (wrong < off)
    if ordered.sum() < 100:
        raise ValueError('Almost no ordered region was found')
    near = cKDTree(r[ordered]).query(cr)[0] < 40
    # Search without the lattice
    top = ndi.maximum_filter(f, size=[int(2 * max(1, round(0.75 * size / s)) + 1) for s in V])
    at = np.argwhere((f == top) & (f > cut) & (mask > 0.92))
    at = at[((at > 0) & (at < np.array(shape) - 1)).all(1)]
    c = at.astype(float)
    for a in range(3):
        e = np.zeros(3, int)
        e[a] = 1
        lo, hi, mi = f[tuple((at - e).T)], f[tuple((at + e).T)], f[tuple(at.T)]
        c[:, a] += np.clip((lo - hi) / (2 * (lo - 2 * mi + hi) + 1e-9), -0.5, 0.5)
    c *= V
    away, i = tree.query(c)
    inside = ordered[i] & (away < 45)
    return dict(q=q, r=r, signal=v, filled=x, ordered=ordered, threshold=cut, multiple=multiple,
                false_rate=float(cx[near].mean()), particles=c[inside],
                particle_signal=f[tuple(at.T)][inside], on_site=float((away[inside] < 15).mean()))


def networks(s):
    """Sort the sites into framework (-1) and networks (0, 1, ...) of sites that are often empty.

    Sites of the repeating unit that are clearly less filled than the others are linked to their
    nearest neighbors of the same kind; what is linked is one network."""
    n = 2 * s['multiple']
    u = s['q'] % n
    code = (u[:, 0] * n + u[:, 1]) * n + u[:, 2]
    x, good = s['filled'], s['ordered']
    units = np.unique(code[good])
    share = np.array([x[good & (code == c)].mean() for c in units])
    table = [((c // n // n, c // n % n, c % n), f) for c, f in zip(units, share)]
    order = np.sort(share)
    jump = np.diff(order)
    net = np.full(len(code), -1)
    if jump.max() < 0.1:
        return net, table, np.zeros(len(code)), {}
    weak = units[share <= order[jump.argmax()]]
    w = np.flatnonzero(np.isin(code, weak))
    # The links are followed on the ideal lattice, where no site is missing.
    span = range(0, 4 * n)
    ideal = np.array([p for p in itertools.product(span, repeat=3)
                      if ((p[0] % n) * n + p[1] % n) * n + p[2] % n in set(weak.tolist())])
    where = {tuple(p): i for i, p in enumerate(ideal)}
    pairs = [(i, where[t]) for i, p in enumerate(ideal) for d in itertools.product((1, -1), repeat=3)
             if (t := tuple(p + np.array(d))) in where]
    a = np.array(pairs)
    _, piece = connected_components(coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), (len(ideal),) * 2), directed=False)
    sizes = np.bincount(piece)
    large = [i for i in np.argsort(-sizes, kind='stable') if sizes[i] > 0.1 * len(ideal)]
    # A network repeats after two cells; the middle of the ideal block has all its sites.
    name = {tuple(p % (2 * n)): large.index(piece[i]) for p, i in zip(ideal, range(len(ideal)))
            if piece[i] in large and (p >= n).all() and (p < 3 * n).all()}
    net[w] = [name.get(tuple(p), -1) for p in s['q'][w] % (2 * n)]
    if len(large) != 2:
        return net, table, np.zeros(len(code)), {'networks': len(large)}
    return (net, table) + _test(s, net, n)


def _test(s, net, n, radius=1.25):
    """Is one network locally full where the other is empty? Every site is judged by its
    neighbors alone, and compared with shuffled data."""
    use = s['ordered'] & (net >= 0)
    P, y, side = s['q'][use] / n, s['filled'][use].astype(float), 1 - 2 * net[use]
    near = cKDTree(P).query_ball_point(P, radius)

    def field(y):
        c = (y - y.mean()) * side
        return c, np.array([c[i].sum() for i in near]) - c

    def agreement(y):
        c, f = field(y)
        return float((c * np.sign(f))[f != 0].mean() / np.abs(c)[f != 0].mean())
    _, f = field(y)
    full = f * side > 0
    out = np.zeros(len(net))
    out[use] = np.where(full, 1, 2)      # 1: on the network that is full here, 2: on the empty one
    return out, dict(networks=2, on_full=float(y[full].mean()), on_empty=float(y[~full].mean()),
                     agreement=agreement(y),
                     agreement_shuffled=agreement(np.random.default_rng(0).permutation(y)))


# ---- scattering -------------------------------------------------------------------------

def structure_factor(x, step=4.0, width=0.0002, bins=300):
    """(q, S(q)) of points, averaged over all directions."""
    n = [int(2**np.ceil(np.log2(e / step + 8))) for e in np.ptp(x, axis=0)]
    g = cp.zeros(n, cp.float32)
    i = cp.asarray(np.round((x - x.min(0)) / step).astype(int) + 2)
    cp.add.at(g, tuple(i.T), cp.ones(len(x), cp.float32))
    P = cp.abs(cp.fft.rfftn(g))**2 / len(x)
    del g
    k = [cp.fft.fftfreq(n[0], step), cp.fft.fftfreq(n[1], step), cp.fft.rfftfreq(n[2], step)]
    i = (cp.sqrt(k[0][:, None, None]**2 + k[1][None, :, None]**2 + k[2][None, None]**2) / width).astype(cp.int32).ravel()
    ok = i < bins
    s = cp.bincount(i[ok], P.ravel()[ok], minlength=bins) / cp.maximum(cp.bincount(i[ok], minlength=bins), 1)
    s = s.get()
    del P, i, ok
    cp.get_default_memory_pool().free_all_blocks()
    return 2 * np.pi * (np.arange(bins) + 0.5) * width, s


def sphere(q, diameter):
    x = q * diameter / 2
    return (3 * (np.sin(x) - x * np.cos(x)) / x**3)**2


# ---- alignment --------------------------------------------------------------------------

def lattice_axes(M):
    """Rotation (rows: directions of a, b, c) closest to the axes of the cell."""
    u, _, v = np.linalg.svd(np.linalg.inv(M).T)
    Q = u @ v
    if np.linalg.det(Q) < 0:
        Q[2] *= -1
    return Q


def rotate(volumes, V, Q, low, n, step):
    """The volumes on a grid of cubic voxels along the rows of Q, starting at low."""
    a, b = cp.meshgrid(cp.arange(n[1]) * step, cp.arange(n[2]) * step, indexing='ij')
    Qc, l, Vc = cp.asarray(Q), cp.asarray(low), cp.asarray(V)[:, None, None]
    out = []
    for v in volumes:
        v = cp.asarray(v, cp.float32)
        new = np.empty(n, np.float32)
        for i in range(n[0]):
            y = cp.stack([cp.full(a.shape, i * step) + l[0], a + l[1], b + l[2]])
            new[i] = cn.map_coordinates(v, cp.tensordot(Qc.T, y, 1) / Vc, order=1).get()
        del v
        cp.get_default_memory_pool().free_all_blocks()
        out.append(new)
    return out


def paint(shape, V, points, values, radius):
    """Balls with these values."""
    out = np.zeros(shape, np.uint8)
    w = np.ceil(radius / V).astype(int)
    off = np.array([q for q in itertools.product(*[range(-a, a + 1) for a in w])
                    if np.linalg.norm(q * V) <= radius])
    i = np.round(points / V).astype(int)[:, None] + off[None]
    ok = ((i >= 0) & (i < np.array(shape))).all(-1)
    out[tuple(i[ok].T)] = np.broadcast_to(np.asarray(values)[:, None], ok.shape)[ok]
    return out
