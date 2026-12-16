"""梯度编码：编码/解码矩阵与验证。

论文：R. Tandon, Q. Lei, A. G. Dimakis, N. Karampatziakis,
      "Gradient Coding: Avoiding Stragglers in Distributed Learning",
      ICML 2017.

模型
----
n 个 worker，数据分成 k = n 份，可容忍 s 个 straggler（掉队节点）。
设 G 是 (n x p) 矩阵，第 j 行是第 j 份数据的 partial gradient。
worker i 计算 y_i = B[i, :] @ G（一个 p 维向量），其中 B 是 n x n 编码矩阵。
对任意一个大小为 n - s 的存活集合 I，都存在向量 a_I 满足
    B[I].T @ a_I = 1_n
于是   a_I.T @ Y[I] = 1_n.T @ G   （即完整梯度）。

本模块实现论文第 3 节的两种构造：
  * fractional repetition  B_frac（要求 n % (s + 1) == 0）
  * cyclic repetition      B_cyc （任意 s < n 均可）
并对所有 C(n, s) 种 straggler 组合逐一求解解码方程，
穷举验证 B-span 条件。
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np


# ---------------------------------------------------------------------------
# 编码矩阵 B
# ---------------------------------------------------------------------------

def fractional_repetition_matrix(n: int, s: int) -> np.ndarray:
    """论文 3.1 节的 B_frac。

    把 n 个 worker 分成 s+1 组，每组 q = n/(s+1) 人。
    组内 q 个 worker 依次领取互不重叠、大小为 s+1 的分区块
    （合起来正好覆盖全部 n 份数据）；每个组都是其他组的完整副本。
    因此每份数据恰好被 s+1 个 worker 处理。
    """
    if not (1 <= s < n):
        raise ValueError(f"need 1 <= s < n (got n={n}, s={s})")
    if n % (s + 1) != 0:
        raise ValueError(
            f"fractional repetition needs n % (s+1) == 0 (got n={n}, s={s})"
        )
    q = n // (s + 1)          # 每组 worker 数
    block = s + 1             # 每个 worker 处理的分区数
    B = np.zeros((n, n), dtype=float)
    for i in range(n):
        pos = i % q           # 该 worker 在本组中的位置
        B[i, pos * block:(pos + 1) * block] = 1.0
    return B


def cyclic_repetition_matrix(n: int, s: int, rng: np.random.Generator,
                             max_tries: int = 5000) -> np.ndarray:
    """论文 3.2 节 / 算法 2 的 B_cyc。

    worker i 负责循环连续的 s+1 份分区：
        {i, i+1, ..., i+s} (mod n)。
    系数这样选取：让每一行 b_i 落在随机 s x n 矩阵 H 的零空间中，
    且 H @ 1 = 0。记 j = [i, i+1, ..., i+s]，第 i 行为
        b_i[j[0]] = 1,   b_i[j[1:]] = -H[:, j[1:]]^{-1} H[:, j[0]],
    从而 H @ b_i = 0。于是 B 的各行位于一个包含 1_n 的
    (n-s) 维子空间中；随机 H 能以概率 1 保证任意 n-s 行张成该子空间，
    即满足 B-span 条件。代码会数值验证，极少数坏样本会被重新采样。
    """
    if not (1 <= s < n):
        raise ValueError(f"need 1 <= s < n (got n={n}, s={s})")

    for _ in range(max_tries):
        # 算法 2 用的是 randi(s, n)。小范围整数会频繁产生相等/成比例的列，
        # 违反 MDS 要求（H 的任意 s 列线性无关），使 B-span 条件不成立。
        # 连续随机元素以概率 1 避免这个问题，因此这里改用高斯 H。
        H = rng.normal(size=(s, n))
        H[:, -1] = -H[:, :-1].sum(axis=1)     # 强制 H @ 1 = 0

        B = np.zeros((n, n), dtype=float)
        ok = True
        for i in range(n):
            j = [(i + t) % n for t in range(s + 1)]
            try:
                x = np.linalg.solve(H[:, j[1:]], H[:, j[0]])
            except np.linalg.LinAlgError:
                ok = False
                break
            B[i, j[0]] = 1.0
            B[i, j[1:]] = -x

        if ok and satisfies_bspan(B, s):
            return B

    raise RuntimeError(
        f"could not sample a valid cyclic matrix for n={n}, s={s}"
    )


# ---------------------------------------------------------------------------
# 解码与验证
# ---------------------------------------------------------------------------

def decode_for_alive(B: np.ndarray, alive) -> np.ndarray:
    """求解 B[alive].T @ a = 1（最小二乘；由 B-span 条件保证有精确解）。"""
    alive = list(alive)
    n = B.shape[0]
    a, *_ = np.linalg.lstsq(B[alive].T, np.ones(n), rcond=None)
    return a


def build_decoding_matrix(B: np.ndarray, s: int):
    """对每一种失败模式 I（|alive| = n - s）给出一行解码系数 a_I。

    返回 A（C(n,s) x n）与存活集合列表，满足 A @ B = 1。
    """
    n = B.shape[0]
    scenarios = list(itertools.combinations(range(n), n - s))
    A = np.zeros((len(scenarios), n), dtype=float)
    for r, alive in enumerate(scenarios):
        A[r, list(alive)] = decode_for_alive(B, alive)
    return A, scenarios


def satisfies_bspan(B: np.ndarray, s: int, tol: float = 1e-9) -> bool:
    """条件 1：对任意 (n-s) 行子矩阵，1_n 都落在其行空间中。"""
    ok, _ = bspan_stats(B, s, tol)
    return ok


def bspan_stats(B: np.ndarray, s: int, tol: float = 1e-9):
    """返回 (是否全部通过, B[I].T a = 1 的最差相对残差)。"""
    n = B.shape[0]
    ones = np.ones(n)
    worst = 0.0
    for alive in itertools.combinations(range(n), n - s):
        BI = B[list(alive)]
        a, *_ = np.linalg.lstsq(BI.T, ones, rcond=None)
        res = np.linalg.norm(BI.T @ a - ones) / np.linalg.norm(ones)
        worst = max(worst, res)
        if res > tol:
            return False, worst
    return True, worst


def evaluate_scheme(B: np.ndarray, s: int, p: int,
                    rng: np.random.Generator) -> dict:
    """用随机 partial gradient 穷举检查精确恢复。

    对每种 straggler 组合构造 Y = B[I] @ G，用 a_I 解码，
    并与真实完整梯度比较。同时记录“直接相加存活者”的误差，
    即 'ignore stragglers' 基线的做法。
    """
    n = B.shape[0]
    G = rng.normal(size=(n, p))
    total = G.sum(axis=0)
    total_norm = np.linalg.norm(total)

    decode_errs, naive_errs, coeff_norms = [], [], []
    for alive in itertools.combinations(range(n), n - s):
        a = decode_for_alive(B, alive)
        Y = B[list(alive)] @ G
        decode_errs.append(np.linalg.norm(a @ Y - total) / total_norm)
        naive_errs.append(np.linalg.norm(Y.sum(axis=0) - total) / total_norm)
        coeff_norms.append(np.linalg.norm(a))

    A, scenarios = build_decoding_matrix(B, s)
    AB_err = float(np.max(np.abs(A @ B - 1.0)))

    return {
        "n_scenarios": len(scenarios),
        "max_decode_err": float(max(decode_errs)),
        "mean_decode_err": float(np.mean(decode_errs)),
        "max_naive_err": float(max(naive_errs)),
        "mean_naive_err": float(np.mean(naive_errs)),
        "max_coeff_norm": float(max(coeff_norms)),
        "max_AB_err": AB_err,
        "load_per_worker": np.count_nonzero(B, axis=1),
    }


# ---------------------------------------------------------------------------
# 命令行演示
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build gradient-coding matrices and verify exact recovery."
    )
    parser.add_argument("--n", type=int, default=6, help="number of workers")
    parser.add_argument("--s", type=int, default=2, help="number of stragglers")
    parser.add_argument("--p", type=int, default=8,
                        help="dimension of each partial gradient")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show-matrices", action="store_true",
                        help="print B and A for n <= 8")
    args = parser.parse_args()

    n, s, p = args.n, args.s, args.p
    if not (1 <= s < n):
        parser.error("need 1 <= s < n")

    rng = np.random.default_rng(args.seed)
    schemes = []

    if n % (s + 1) == 0:
        schemes.append(("Fractional repetition",
                        fractional_repetition_matrix(n, s)))
    else:
        print(f"[skip] fractional repetition: n={n} is not divisible by "
              f"s+1={s + 1}; use the cyclic scheme instead.")

    schemes.append(("Cyclic repetition",
                    cyclic_repetition_matrix(n, s, rng)))

    for name, B in schemes:
        stats = evaluate_scheme(B, s, p, rng)
        loads = stats["load_per_worker"]
        print()
        print(f"== {name} ==")
        print(f"   n={n} workers, s={s} stragglers, "
              f"partitions per worker: {sorted(set(loads.tolist()))}")
        print(f"   failure patterns checked      : {stats['n_scenarios']} "
              f"(= C({n},{s}))")
        print(f"   max |A B - 1|                 : "
              f"{stats['max_AB_err']:.2e}")
        print(f"   max relative decoding error   : "
              f"{stats['max_decode_err']:.2e}")
        print(f"   mean relative decoding error  : "
              f"{stats['mean_decode_err']:.2e}")
        print(f"   max relative naive-sum error  : "
              f"{stats['max_naive_err']:.2e}  "
              f"(why coding / decoding is needed)")
        if args.show_matrices and n <= 8:
            np.set_printoptions(precision=3, suppress=True)
            print("   B =")
            print(B)
            A, _ = build_decoding_matrix(B, s)
            print("   A (one row per failure pattern) =")
            print(A)


if __name__ == "__main__":
    main()
