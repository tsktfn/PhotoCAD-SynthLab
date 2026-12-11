"""Crack-free local mesh refinement (edge bisection, red-green) + position welding helpers. Pure NumPy.

Split decisions depend only on edge geometry (length, distance to the region centre), so the
unwelded duplicates OCP creates along B-rep face borders (and the UV-chart duplicates) are split
identically -> no T-junctions and no cracks after displacement.
"""

from __future__ import annotations

import numpy as np


def weld_ids(P: np.ndarray, q: float = 1e-5) -> np.ndarray:
    """Integer id per vertex; vertices closer than ~q (mm) share an id."""
    key = np.round(P / q).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def _seg_dist(P0: np.ndarray, P1: np.ndarray, c: np.ndarray) -> np.ndarray:
    d = P1 - P0
    dd = np.maximum(np.einsum("ij,ij->i", d, d), 1e-30)
    t = np.clip(np.einsum("ij,ij->i", c[None] - P0, d) / dd, 0.0, 1.0)
    q = P0 + t[:, None] * d
    return np.linalg.norm(q - c[None], axis=1)


class EditableMesh:
    """Unwelded triangle mesh with per-vertex (pos, normal, uv) and per-face (group, brep) attributes."""

    def __init__(self, V, N, UV, F, FG, FB, FO=None, FL=None):
        self.V = np.asarray(V, np.float64)
        self.N = np.asarray(N, np.float64)
        self.UV = np.asarray(UV, np.float64)
        self.F = np.asarray(F, np.int64)
        # per-face attributes carried through every refinement: chart, B-rep face, defect owner, label
        self.FA = {
            "g": np.asarray(FG, np.int8),
            "b": np.asarray(FB, np.int32),
            "o": np.full(len(self.F), -1, np.int16) if FO is None else np.asarray(FO, np.int16),
            "l": np.ones(len(self.F), np.uint8) if FL is None else np.asarray(FL, np.uint8),
        }

    @property
    def FG(self) -> np.ndarray:
        return self.FA["g"]

    def copy(self) -> "EditableMesh":
        return EditableMesh(self.V.copy(), self.N.copy(), self.UV.copy(), self.F.copy(), self.FA["g"].copy(),
                            self.FA["b"].copy(), self.FA["o"].copy(), self.FA["l"].copy())

    # ------------------------------------------------------------------
    def faces_near(self, c: np.ndarray, R: float, F: np.ndarray | None = None) -> np.ndarray:
        F = self.F if F is None else F
        T = self.V[F]
        lo, hi = T.min(1), T.max(1)
        return np.nonzero(np.all(lo <= c + R, 1) & np.all(hi >= c - R, 1))[0]

    def refine(self, c: np.ndarray, R: float, L: float, max_iter: int = 22) -> int:
        """Bisect every edge longer than L that passes within R of c (iterated). Returns #new vertices."""
        c = np.asarray(c, np.float64)
        act = self.faces_near(c, R)
        if len(act) == 0:
            return 0
        keep_mask = np.ones(len(self.F), bool)
        keep_mask[act] = False
        F_out, A_out = self.F[keep_mask], {k: v[keep_mask] for k, v in self.FA.items()}
        F_in, A_in = self.F[act], {k: v[act] for k, v in self.FA.items()}
        V, Nn, UV = [self.V], [self.N], [self.UV]
        nV = len(self.V)
        n_new = 0
        Vcat = self.V
        for _ in range(max_iter):
            E = np.stack([F_in[:, [0, 1]], F_in[:, [1, 2]], F_in[:, [2, 0]]], 1).reshape(-1, 2)
            Es = np.sort(E, 1)
            key = Es[:, 0] * np.int64(nV) + Es[:, 1]
            uk, inv = np.unique(key, return_inverse=True)
            a, b = uk // nV, uk % nV
            p0, p1 = Vcat[a], Vcat[b]
            ln = np.linalg.norm(p1 - p0, axis=1)
            sp = (ln > L) & (_seg_dist(p0, p1, c) < R)
            if not sp.any():
                break
            ns_ = int(sp.sum())
            mid = np.full(len(uk), -1, np.int64)
            mid[sp] = nV + np.arange(ns_)
            Nc = np.concatenate(Nn) if len(Nn) > 1 else Nn[0]
            UVc = np.concatenate(UV) if len(UV) > 1 else UV[0]
            newP = 0.5 * (p0[sp] + p1[sp])
            newN = Nc[a[sp]] + Nc[b[sp]]
            newN /= np.maximum(np.linalg.norm(newN, axis=1, keepdims=True), 1e-12)
            newUV = 0.5 * (UVc[a[sp]] + UVc[b[sp]])
            V, Nn, UV = [Vcat, newP], [Nc, newN], [UVc, newUV]
            Vcat = np.concatenate(V)
            nV += ns_
            n_new += ns_
            m = mid[inv].reshape(-1, 3)
            cnt = (m >= 0).sum(1)
            outF = [F_in[cnt == 0]]
            outA = {k: [v[cnt == 0]] for k, v in A_in.items()}
            # ---- 3 splits (red) ----
            s3 = cnt == 3
            if s3.any():
                f, mm = F_in[s3], m[s3]
                A, B, C = f[:, 0], f[:, 1], f[:, 2]
                m0, m1, m2 = mm[:, 0], mm[:, 1], mm[:, 2]
                outF.append(np.concatenate([np.stack([A, m0, m2], 1), np.stack([m0, B, m1], 1), np.stack([m2, m1, C], 1), np.stack([m0, m1, m2], 1)]))
                for k_, v_ in A_in.items():
                    outA[k_].append(np.tile(v_[s3], 4))
            # ---- 1 split: rotate so the split edge is e0 ----
            s1 = cnt == 1
            if s1.any():
                f, mm = F_in[s1], m[s1]
                k = np.argmax(mm >= 0, axis=1)
                idx = (np.arange(3)[None, :] + k[:, None]) % 3
                f = np.take_along_axis(f, idx, 1)
                mm = np.take_along_axis(mm, idx, 1)
                A, B, C, m0 = f[:, 0], f[:, 1], f[:, 2], mm[:, 0]
                outF.append(np.concatenate([np.stack([A, m0, C], 1), np.stack([m0, B, C], 1)]))
                for k_, v_ in A_in.items():
                    outA[k_].append(np.tile(v_[s1], 2))
            # ---- 2 splits: rotate so the unsplit edge is e2 ----
            s2 = cnt == 2
            if s2.any():
                f, mm = F_in[s2], m[s2]
                j = np.argmax(mm < 0, axis=1)
                k = (j + 1) % 3
                idx = (np.arange(3)[None, :] + k[:, None]) % 3
                f = np.take_along_axis(f, idx, 1)
                mm = np.take_along_axis(mm, idx, 1)
                A, B, C, m0, m1 = f[:, 0], f[:, 1], f[:, 2], mm[:, 0], mm[:, 1]
                outF.append(np.concatenate([np.stack([m0, B, m1], 1), np.stack([A, m0, m1], 1), np.stack([A, m1, C], 1)]))
                for k_, v_ in A_in.items():
                    outA[k_].append(np.tile(v_[s2], 3))
            F_in = np.concatenate(outF)
            A_in = {k_: np.concatenate(v_) for k_, v_ in outA.items()}
        self.V = Vcat
        self.N = np.concatenate(Nn) if len(Nn) > 1 else Nn[0]
        self.UV = np.concatenate(UV) if len(UV) > 1 else UV[0]
        self.F = np.concatenate([F_out, F_in])
        self.FA = {k_: np.concatenate([A_out[k_], A_in[k_]]) for k_ in self.FA}
        return n_new

    # ------------------------------------------------------------------
    def face_normals(self, F: np.ndarray | None = None) -> np.ndarray:
        F = self.F if F is None else F
        n = np.cross(self.V[F[:, 1]] - self.V[F[:, 0]], self.V[F[:, 2]] - self.V[F[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def recompute_normals(self, vids: np.ndarray) -> None:
        """Area-weighted normals for the given vertex ids from their incident faces (index adjacency)."""
        if len(vids) == 0:
            return
        sel = np.zeros(len(self.V), bool)
        sel[vids] = True
        fm = sel[self.F].any(1)
        F = self.F[fm]
        n = np.cross(self.V[F[:, 1]] - self.V[F[:, 0]], self.V[F[:, 2]] - self.V[F[:, 0]])
        acc = np.zeros((len(self.V), 3))
        for k in range(3):
            np.add.at(acc, F[:, k], n)
        nn = acc[vids]
        ln = np.linalg.norm(nn, axis=1, keepdims=True)
        ok = ln[:, 0] > 1e-20
        self.N[vids[ok]] = nn[ok] / ln[ok]


def submesh(V: np.ndarray, N: np.ndarray, UV: np.ndarray, F: np.ndarray):
    """Compact (V, N, UV, F) for a subset of faces."""
    used, inv = np.unique(F.reshape(-1), return_inverse=True)
    return V[used], N[used], UV[used], inv.reshape(-1, 3)


def smooth_normals_from_faces(V: np.ndarray, F: np.ndarray, N_fallback: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    acc = np.zeros_like(V)
    for k in range(3):
        np.add.at(acc, F[:, k], n)
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    out = N_fallback.copy()
    ok = ln[:, 0] > 1e-20
    out[ok] = acc[ok] / ln[ok]
    return out
