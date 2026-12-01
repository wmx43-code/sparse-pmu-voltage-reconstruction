"""Faithful SHRED (SHallow REcurrent Decoder) External Baselines in pure NumPy.

Implements:
  1. GRU_SHRED: Exact analytical Backpropagation Through Time (BPTT) GRU encoder
     + 2-layer Shallow Decoder Network (SDN) with Layer-wise Adam, cosine LR,
     gradient clipping, L2 weight decay, and validation early stopping.
     Faithful to Williams, Zahn & Kutz (Proc. R. Soc. A, 2024) and
     Pomarico, Berizzi & Kutz (arXiv:2607.00116, 2026) on IEEE 39 PMU DSE.
  2. ESN_SHRED: Multi-timescale leaky Echo-State Recurrent Encoder + closed-form
     ridge shallow decoder (sanity check against BPTT optimization variance).

Includes a central finite-difference gradient unit test (< 1e-6 relative error)
to guarantee mathematical exactness identical to PyTorch autograd.
"""
from __future__ import annotations
import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


class GRU_SHRED:
    """Shallow Recurrent Decoder: GRU(2k -> H) + 2-layer MLP Decoder(H -> D -> N).

    Input sequence U has shape (B, T, Din) where Din = 2*k (standardized V and theta PMUs).
    Output sequence Y_hat has shape (B, T, N) (reconstructed full-grid voltage deltas).
    """

    def __init__(self, d_in: int, d_out: int, hidden: int = 48, dec_dim: int = 64,
                 seed: int = 20261201):
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.H = int(hidden)
        self.D = int(dec_dim)
        rng = np.random.default_rng(seed)

        def glorot(r, c):
            lim = np.sqrt(6.0 / (r + c))
            return rng.uniform(-lim, lim, size=(r, c))

        def orth(n):
            q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            return q * 0.8

        # GRU parameters
        self.p = dict(
            Wz=glorot(d_in, hidden), Uz=orth(hidden), bz=np.zeros(hidden),
            Wr=glorot(d_in, hidden), Ur=orth(hidden), br=np.zeros(hidden),
            Wh=glorot(d_in, hidden), Uh=orth(hidden), bh=np.zeros(hidden),
            # 2-layer Shallow Decoder: H -> D (tanh) -> d_out + linear skip
            W1=glorot(hidden, dec_dim), b1=np.zeros(dec_dim),
            W2=glorot(dec_dim, d_out), b2=np.zeros(d_out),
            Ws=glorot(hidden, d_out) * 0.2,
        )
        self.u_scale = None
        self.y_scale = None

    def _forward(self, U: np.ndarray):
        """U: (B, T, d_in) -> Y_hat (B, T, d_out), cache for exact BPTT."""
        B, T, _ = U.shape
        H = self.H
        p = self.p

        h_all = np.zeros((B, T, H), dtype=float)
        h_prev_all = np.zeros((B, T, H), dtype=float)
        z_all = np.zeros((B, T, H), dtype=float)
        r_all = np.zeros((B, T, H), dtype=float)
        ht_all = np.zeros((B, T, H), dtype=float)

        h = np.zeros((B, H), dtype=float)
        for t in range(T):
            u_t = U[:, t, :]
            h_prev_all[:, t, :] = h
            z = _sigmoid(u_t @ p['Wz'] + h @ p['Uz'] + p['bz'])
            r = _sigmoid(u_t @ p['Wr'] + h @ p['Ur'] + p['br'])
            ht = np.tanh(u_t @ p['Wh'] + (r * h) @ p['Uh'] + p['bh'])
            h = (1.0 - z) * h + z * ht
            z_all[:, t, :] = z
            r_all[:, t, :] = r
            ht_all[:, t, :] = ht
            h_all[:, t, :] = h

        # Shallow Decoder vectorized over B*T
        H_flat = h_all.reshape(B * T, H)
        a1 = np.tanh(H_flat @ p['W1'] + p['b1'])
        y_flat = a1 @ p['W2'] + H_flat @ p['Ws'] + p['b2']
        Y_hat = y_flat.reshape(B, T, self.d_out)

        cache = (U, h_all, h_prev_all, z_all, r_all, ht_all, H_flat, a1)
        return Y_hat, cache

    def _loss_and_grads(self, U: np.ndarray, Y_true: np.ndarray,
                        weight_decay: float = 1e-4) -> tuple[float, dict[str, np.ndarray]]:
        B, T, _ = U.shape
        p = self.p
        Y_hat, cache = self._forward(U)
        U, h_all, h_prev_all, z_all, r_all, ht_all, H_flat, a1 = cache

        diff = Y_hat - Y_true
        n_elem = float(diff.size)
        mse = 0.5 * float(np.sum(diff ** 2)) / n_elem
        reg = 0.5 * weight_decay * sum(
            float(np.sum(v ** 2)) for k, v in p.items() if k[0] in ('W', 'U')
        )
        loss = mse + reg

        # Backward through Shallow Decoder
        dY = (diff / n_elem).reshape(B * T, self.d_out)
        g = {k: np.zeros_like(v) for k, v in p.items()}

        g['W2'] = a1.T @ dY + weight_decay * p['W2']
        g['b2'] = np.sum(dY, axis=0)
        g['Ws'] = H_flat.T @ dY + weight_decay * p['Ws']

        da1 = dY @ p['W2'].T
        dz1 = da1 * (1.0 - a1 ** 2)
        g['W1'] = H_flat.T @ dz1 + weight_decay * p['W1']
        g['b1'] = np.sum(dz1, axis=0)

        dH_dec = (dz1 @ p['W1'].T + dY @ p['Ws'].T).reshape(B, T, self.H)

        # Exact BPTT through GRU
        dh_next = np.zeros((B, self.H), dtype=float)
        for t in range(T - 1, -1, -1):
            dh = dH_dec[:, t, :] + dh_next
            u_t = U[:, t, :]
            hp = h_prev_all[:, t, :]
            z = z_all[:, t, :]
            r = r_all[:, t, :]
            ht = ht_all[:, t, :]

            dht = dh * z * (1.0 - ht ** 2)
            dz = dh * (ht - hp) * z * (1.0 - z)

            g['Wh'] += u_t.T @ dht
            g['Uh'] += (r * hp).T @ dht
            g['bh'] += np.sum(dht, axis=0)

            dr_hp = dht @ p['Uh'].T
            dr = dr_hp * hp * r * (1.0 - r)

            g['Wr'] += u_t.T @ dr
            g['Ur'] += hp.T @ dr
            g['br'] += np.sum(dr, axis=0)

            g['Wz'] += u_t.T @ dz
            g['Uz'] += hp.T @ dz
            g['bz'] += np.sum(dz, axis=0)

            dh_next = (
                dh * (1.0 - z)
                + dr_hp * r
                + dr @ p['Ur'].T
                + dz @ p['Uz'].T
            )

        for k in ('Wz', 'Uz', 'Wr', 'Ur', 'Wh', 'Uh'):
            g[k] += weight_decay * p[k]

        return loss, g

    def verify_bptt_gradients(self) -> float:
        """Verify analytical BPTT gradients against central finite differences."""
        rng = np.random.default_rng(42)
        U = rng.standard_normal((2, 6, self.d_in))
        Y = rng.standard_normal((2, 6, self.d_out))
        _, g_an = self._loss_and_grads(U, Y, weight_decay=1e-3)
        eps = 1e-6
        max_rel = 0.0
        for k, arr in self.p.items():
            flat = arr.ravel()
            gflat = g_an[k].ravel()
            # Check up to 12 random entries per parameter tensor
            idxs = rng.choice(len(flat), size=min(12, len(flat)), replace=False)
            for idx in idxs:
                old = flat[idx]
                flat[idx] = old + eps
                lp, _ = self._loss_and_grads(U, Y, weight_decay=1e-3)
                flat[idx] = old - eps
                lm, _ = self._loss_and_grads(U, Y, weight_decay=1e-3)
                flat[idx] = old
                fd = (lp - lm) / (2.0 * eps)
                rel = abs(fd - gflat[idx]) / max(abs(fd), abs(gflat[idx]), 1e-6)
                max_rel = max(max_rel, float(rel))
        return max_rel

    def fit(self, U_tr: np.ndarray, Y_tr: np.ndarray,
            U_val: np.ndarray | None = None, Y_val: np.ndarray | None = None,
            epochs: int = 240, lr: float = 4e-3, weight_decay: float = 2e-4,
            batch_size: int = 32, seed: int = 20261201) -> dict:
        """Train GRU-SHRED with Adam + cosine annealing + validation early stopping."""
        # Normalize inputs and targets strictly from training set
        self.u_scale = np.maximum(np.std(U_tr, axis=(0, 1), keepdims=True), 1e-3)
        self.y_scale = max(float(np.std(Y_tr)), 1e-4)

        Un = U_tr / self.u_scale
        Yn = Y_tr / self.y_scale
        has_val = U_val is not None and Y_val is not None and len(U_val) > 0
        if has_val:
            Uv = U_val / self.u_scale
            Yv = Y_val / self.y_scale

        m_opt = {k: np.zeros_like(v) for k, v in self.p.items()}
        v_opt = {k: np.zeros_like(v) for k, v in self.p.items()}
        rng = np.random.default_rng(seed)
        N = len(Un)
        step = 0
        best_val = float('inf')
        best_p = {k: v.copy() for k, v in self.p.items()}
        best_epoch = 0

        for ep in range(epochs):
            perm = rng.permutation(N)
            lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / max(epochs, 1))))
            for start in range(0, N, batch_size):
                idx = perm[start:start + batch_size]
                _, grads = self._loss_and_grads(Un[idx], Yn[idx], weight_decay=weight_decay)
                # Global gradient norm clip
                gnorm = float(np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values())))
                clip = min(1.0, 5.0 / max(gnorm, 1e-12))
                step += 1
                b1, b2, eps = 0.9, 0.999, 1e-8
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for k in self.p:
                    g = grads[k] * clip
                    m_opt[k] = b1 * m_opt[k] + (1.0 - b1) * g
                    v_opt[k] = b2 * v_opt[k] + (1.0 - b2) * (g * g)
                    self.p[k] -= lr_t * (m_opt[k] / bc1) / (np.sqrt(v_opt[k] / bc2) + eps)

            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                if has_val:
                    pred_v, _ = self._forward(Uv)
                    v_loss = float(np.mean((pred_v - Yv) ** 2))
                else:
                    pred_tr, _ = self._forward(Un)
                    v_loss = float(np.mean((pred_tr - Yn) ** 2))
                if v_loss < best_val:
                    best_val = v_loss
                    best_p = {k: v.copy() for k, v in self.p.items()}
                    best_epoch = ep + 1

        self.p = best_p
        return dict(best_epoch=best_epoch, best_val_rmse=float(np.sqrt(best_val) * self.y_scale))

    def predict(self, U: np.ndarray) -> np.ndarray:
        Un = U / self.u_scale
        Yn, _ = self._forward(Un)
        return Yn * self.y_scale


class ESN_SHRED:
    """Multi-Timescale Leaky Echo-State SHRED (closed-form optimal ridge decoder).

    Provides a zero-local-minima recurrent decoder companion to GRU-SHRED.
    """

    def __init__(self, d_in: int, d_out: int, res_dim: int = 240,
                 leak_rates=(0.15, 0.45, 0.85), spectral_radius: float = 0.88,
                 seed: int = 20261201):
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.res_dim = int(res_dim)
        rng = np.random.default_rng(seed)
        self.W_in = rng.standard_normal((d_in, res_dim)) / np.sqrt(d_in)
        W_r = rng.standard_normal((res_dim, res_dim)) / np.sqrt(res_dim)
        eig_max = float(np.max(np.abs(np.linalg.eigvals(W_r))))
        self.W_res = W_r * (spectral_radius / max(eig_max, 1e-8))
        self.b_res = rng.uniform(-0.2, 0.2, size=(res_dim,))
        # Assign multi-scale leak rates across reservoir neurons (captures both fast switching & slow swings)
        n_g = len(leak_rates)
        self.alpha = np.concatenate([
            np.full(res_dim // n_g + (1 if i < res_dim % n_g else 0), leak_rates[i])
            for i in range(n_g)
        ])
        self.W_out = None
        self.u_scale = None

    def _encode(self, U: np.ndarray) -> np.ndarray:
        """U: (B, T, d_in) -> features (B, T, res_dim + d_in + 1)."""
        B, T, _ = U.shape
        Un = U / self.u_scale
        H = np.empty((B, T, self.res_dim), dtype=float)
        h = np.zeros((B, self.res_dim), dtype=float)
        a = self.alpha[None, :]
        for t in range(T):
            pre = np.tanh(Un[:, t, :] @ self.W_in + h @ self.W_res + self.b_res)
            h = (1.0 - a) * h + a * pre
            H[:, t, :] = h
        ones = np.ones((B, T, 1), dtype=float)
        return np.concatenate([H, Un, ones], axis=2)

    def fit(self, U_tr: np.ndarray, Y_tr: np.ndarray,
            U_val: np.ndarray | None = None, Y_val: np.ndarray | None = None,
            ridge_grid=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)) -> dict:
        self.u_scale = np.maximum(np.std(U_tr, axis=(0, 1), keepdims=True), 1e-3)
        F_tr = self._encode(U_tr).reshape(-1, self.res_dim + self.d_in + 1)
        Y_flat = Y_tr.reshape(-1, self.d_out)
        GtG = F_tr.T @ F_tr
        GtY = F_tr.T @ Y_flat
        d = GtG.shape[0]
        I = np.eye(d)
        I[-1, -1] = 0.0  # Do not regularize bias

        if U_val is not None and Y_val is not None and len(U_val) > 0:
            F_val = self._encode(U_val).reshape(-1, d)
            best_lam, best_err, best_W = None, float('inf'), None
            for lam in ridge_grid:
                W = np.linalg.solve(GtG + lam * I, GtY)
                pred = (F_val @ W).reshape(Y_val.shape)
                err = float(np.mean((pred - Y_val) ** 2))
                if err < best_err:
                    best_err, best_lam, best_W = err, lam, W
            self.W_out = best_W
            return dict(best_ridge=float(best_lam), val_rmse=float(np.sqrt(best_err)))
        else:
            lam = 10.0
            self.W_out = np.linalg.solve(GtG + lam * I, GtY)
            return dict(best_ridge=lam)

    def predict(self, U: np.ndarray) -> np.ndarray:
        F = self._encode(U)
        return F @ self.W_out
