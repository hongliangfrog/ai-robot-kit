"""线性二次调节器（控制导航待办 C2）。

- `dare(A, B, Q, R)`：离散代数 Riccati 方程（迭代法，带收敛判据）；
- `dlqr(A, B, Q, R)`：无限时域增益 K（u = −K x）；
- `finite_horizon(A, B, Q, R, Qf, N)`：有限时域逆推，返回每步增益（时变系统可逐步传入 A/B 列表）；
- `c2d(A, B, dt)`：连续系统零阶保持离散化（矩阵指数，Padé 缩放平方法，不依赖 scipy）。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _expm(M: np.ndarray) -> np.ndarray:
    """矩阵指数：缩放平方 + 6 阶 Padé。"""
    n = M.shape[0]
    norm = float(np.linalg.norm(M, ord=np.inf))
    s = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0.5 else 0
    A = M / (2**s)
    c = [1.0, 0.5, 5 / 44, 1 / 66, 1 / 792, 1 / 15840, 1 / 665280]
    X = np.eye(n)
    N = np.eye(n)
    D = np.eye(n)
    for k in range(1, 7):
        X = A @ X
        N = N + c[k] * X
        D = D + ((-1) ** k) * c[k] * X
    E = np.linalg.solve(D, N)
    for _ in range(s):
        E = E @ E
    return E


def c2d(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A * dt, B * dt
    E = _expm(M)
    return E[:n, :n], E[:n, n:]


def dare(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    max_iter: int = 10000,
    tol: float = 1e-10,
) -> np.ndarray:
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    Q, R = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(R, float))
    P = Q.copy()
    for _ in range(max_iter):
        BtP = B.T @ P
        Pn: np.ndarray = A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + BtP @ B, BtP @ A) + Q
        Pn = (Pn + Pn.T) / 2
        if float(np.max(np.abs(Pn - P))) < tol * max(1.0, float(np.max(np.abs(Pn)))):
            return Pn
        P = Pn
    raise ArithmeticError("DARE 未收敛（系统可能不可镇定）")


def dlqr(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (K, P)：u = −K x。"""
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    R = np.atleast_2d(np.asarray(R, float))
    P = dare(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


def finite_horizon(
    A: np.ndarray | Sequence[np.ndarray],
    B: np.ndarray | Sequence[np.ndarray],
    Q: np.ndarray,
    R: np.ndarray,
    Qf: np.ndarray,
    N: int,
) -> list[np.ndarray]:
    """有限时域 LQR：返回 [K_0, …, K_{N-1}]。A / B 可以是每步一个的列表（时变线性化）。"""
    As = list(A) if isinstance(A, (list, tuple)) else [np.asarray(A, float)] * N
    Bs = list(B) if isinstance(B, (list, tuple)) else [np.asarray(B, float)] * N
    if len(As) != N or len(Bs) != N:
        raise ValueError("A / B 列表长度应为 N")
    R = np.atleast_2d(np.asarray(R, float))
    P = np.atleast_2d(np.asarray(Qf, float))
    Ks: list[np.ndarray] = [np.zeros(0)] * N
    for k in reversed(range(N)):
        a, b = np.atleast_2d(As[k]), np.atleast_2d(Bs[k])
        K = np.linalg.solve(R + b.T @ P @ b, b.T @ P @ a)
        P = Q + a.T @ P @ (a - b @ K)
        P = (P + P.T) / 2
        Ks[k] = K
    return Ks
