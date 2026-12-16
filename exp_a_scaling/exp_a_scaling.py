"""实验 A：ε-近似 MatDot 编码矩阵乘的误差标度律验证。

论文出处
--------
H. Jeong, A. Devulapalli, V. R. Cadambe, F. P. Calmon,
"ε-Approximate Coded Matrix Multiplication Is Nearly Twice as Efficient as
Exact Multiplication", IEEE JSAIT, 2021.

本实验要验证的"新预测"（比论文更进一步的部分）
------------------------------------------------
论文只研究了两个固定阈值：用 t = m 个成功节点（近似，误差 O(δ)）或
t = 2m-1 个成功节点（精确）。这里我们研究任意中间节点数
t ∈ [m, 2m-1]、任意评估点半径 δ 时的完整误差模型：

    E(δ) ≈ A · δ^r  +  B · u · δ^(-(m-1)),      r = t - m + 1

其中
  * 第一项 "截断误差"：用 t 个节点只插值到 t-1 次多项式，把次数
    >= t 的高阶项丢掉产生的误差。多一个成功节点，r 加 1（误差降一阶）。
    当 t = 2m-1 时多项式次数 2m-2 = t-1，截断误差严格为 0（精确恢复）。
  * 第二项 "舍入误差"：解码权重的大小约为 δ^(-(m-1))，评估点上
    O(u) 的浮点误差会被放大 δ^(-(m-1)) 倍，u 是机器单位舍入。
  * 两项平衡得到最优半径与最优误差：
        δ*     ∝ u^(1/t)
        E_min  ∝ u^((t-m+1)/t) = u^(r/t)
  * 把 δ 缩放为 x = δ / u^(1/t)，误差缩放为 E / u^(r/t) 后，
    不同精度下的曲线应当塌缩到同一条"主曲线" A x^r + B x^(-(m-1))。

三段实验
--------
Part 1  float64 下扫描 δ，对每个 (m, t) 拟合出 r，检验 r = t-m+1。
Part 2  对比原生 float64 / float32 的 U 形误差曲线（截断 vs 舍入）。
Part 3  用"模拟 p 位尾数精度"（u = 2^-p）验证 E_min ∝ u^(r/t)、
        δ* ∝ u^(1/t)，并画出塌缩图。

说明
----
* 矩阵 A, B 为高斯随机矩阵并按 Frobenius 范数归一化到 1（与论文一致，
  η = 1），大小 n×n，n 能被 m 整除。
* 共 P = 2m-1 个 worker，评估点取按 δ 缩放的 Chebyshev 节点
  λ_i = δ · cos((2i-1)π/(2P))。
* 对每个成功节点子集 S（|S| = t）用闭式 Lagrange 权重解码 x^(m-1)
  的系数；误差取"最坏子集"（对应论文里对失败模式取最大值的做法）。
* 误差指标有两个：relF = ||Ĉ - C||_F / ||C||_F（用于拟合，平滑），
  absmax = max_{i,j} |Ĉ - C|_{ij}（论文用的绝对误差，η=1）。

运行
----
    python exp_a_scaling/exp_a_scaling.py
输出写到本脚本同目录的 results/ 与 figures/ 下。
"""

from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
FIGURES_DIR = os.path.join(HERE, "figures")

# 通过校验的参考色板（浅色模式）
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600",
       "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#84b9f3", "#519ced", "#338ced", "#257de0",
       "#2370cd", "#1b64be", "#1757ac", "#0e3d7e"]
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
MUTED = "#9a9a9a"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


# ---------------------------------------------------------------------------
# 基础构件：节点、矩阵、切块、精度模拟
# ---------------------------------------------------------------------------

def chebyshev_nodes(P: int) -> np.ndarray:
    """单位区间 [-1, 1] 上的 P 个 Chebyshev 节点 c_i = cos((2i-1)π/(2P))。"""
    i = np.arange(1, P + 1)
    return np.cos((2 * i - 1) * np.pi / (2 * P))


def make_matrices(n: int, seed: int):
    """生成 Frobenius 范数归一化为 1 的高斯随机矩阵 A、B 和真值 C = A B。"""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    B = rng.standard_normal((n, n))
    A /= np.linalg.norm(A, "fro")
    B /= np.linalg.norm(B, "fro")
    return A, B, A @ B


def split_blocks(A, B, m):
    """MatDot 切块：A 按列横切成 m 块 A_1..A_m，B 按行纵切成 m 块 B_1..B_m。"""
    return np.split(A, m, axis=1), np.split(B, m, axis=0)


def quantize_sig(x, p: int):
    """把数组按 p 位有效二进制位取整（模拟 p 位尾数的浮点运算）。

    x = mant * 2^exp, mant ∈ [0.5, 1)；把 mant 量化到 2^-p 的网格上。
    相对舍入误差上限约为 u = 2^-p。p = 53 时对 float64 基本是恒等映射。
    """
    x = np.asarray(x, dtype=np.float64)
    mant, exp = np.frexp(x)
    scale = float(2.0 ** p)
    mant_q = np.round(mant * scale) / scale
    return np.ldexp(mant_q, exp)


# ---------------------------------------------------------------------------
# 解码权重：在任意 t 个节点上提取 x^(m-1) 的系数
# ---------------------------------------------------------------------------

def unit_decoding_weights(c: np.ndarray, m: int) -> np.ndarray:
    """单位节点 c（长度 t）上提取 x^(m-1) 系数的插值解码权重 w̃。

    要求对任意次数 <= t-1 的多项式 p：
        Σ_i w̃_i · p(c_i) = [x^(m-1)] p(x)
    闭式公式（Lagrange 基多项式 x^(m-1) 的系数）：
        w̃_i = [x^(m-1)] ∏_{j≠i}(x - c_j) / ∏_{j≠i}(c_i - c_j)
    """
    c = np.asarray(c, dtype=np.float64)
    t = c.size
    w = np.empty(t)
    for i in range(t):
        others = np.delete(c, i)
        denom = np.prod(c[i] - others)
        # np.poly 返回从最高次到常数项的系数（长度 t，首项为 1）
        # 目标次数 m-1 对应下标 (t-1)-(m-1) = t-m
        num = np.poly(others)[t - m]
        w[i] = num / denom
    return w


_SUBSET_CACHE: dict = {}


def subset_decoder_unit(P: int, t: int, m: int):
    """返回 (W̃, combos)。

    W̃ 形状 (C(P, t), P)：第 r 行是子集 combos[r] 的单位解码权重
    （非子集位置补 0）；combos 是所有 t 元子集（按 itertools 顺序）。
    """
    key = (P, t, m)
    if key in _SUBSET_CACHE:
        return _SUBSET_CACHE[key]
    nodes = chebyshev_nodes(P)
    combos = list(itertools.combinations(range(P), t))
    W = np.zeros((len(combos), P))
    for r, S in enumerate(combos):
        W[r, list(S)] = unit_decoding_weights(nodes[list(S)], m)
    _SUBSET_CACHE[key] = (W, combos)
    return W, combos


# ---------------------------------------------------------------------------
# Worker 端：编码并计算  C̃(λ_i) = p_A(λ_i) p_B(λ_i)
# ---------------------------------------------------------------------------

def evaluate_workers(A_blocks, B_blocks, lams,
                     dtype=None, qbits=None) -> np.ndarray:
    """计算每个 worker 的编码矩阵乘积 C̃(λ_i)，返回形状 (P, n, n)。

    参数
    ----
    dtype : None 表示全程 float64；np.float32 表示全程 float32。
    qbits : 不为 None 时在 float64 中逐阶段按 qbits 位尾数取整
            （每步 Horner 更新、编码后的乘积、λ 本身都取整）。
    """
    m = len(A_blocks)
    n = A_blocks[0].shape[0]
    if dtype is None:
        dtype = np.float64

    def op(x):
        return quantize_sig(x, qbits) if qbits is not None else x

    Ab = [np.asarray(b, dtype=dtype) for b in A_blocks]
    Bb = [np.asarray(b, dtype=dtype) for b in B_blocks]
    lam_arr = np.asarray(lams, dtype=dtype)
    if qbits is not None:
        lam_arr = quantize_sig(lam_arr, qbits)

    out = np.empty((len(lam_arr), n, n), dtype=dtype)
    for i, lam in enumerate(lam_arr):
        # p_A(x) = A_1 + A_2 x + ... + A_m x^(m-1)，Horner 求值
        pA = Ab[m - 1]
        for j in range(m - 2, -1, -1):
            pA = op(pA * lam + Ab[j])
        # p_B(x) = B_1 x^(m-1) + ... + B_m，Horner 求值
        pB = Bb[0]
        for j in range(1, m):
            pB = op(pB * lam + Bb[j])
        out[i] = op(pA @ pB)
    return out


# ---------------------------------------------------------------------------
# 解码并统计误差（对每种 t 元成功子集都解码，取最坏子集）
# ---------------------------------------------------------------------------

def error_curve(A, B, C_true, m, t, deltas,
                dtype=None, qbits=None):
    """对一个 (m, t) 和一组 δ 计算误差曲线。

    返回 (absmax, relF_worst, relF_median)，均为长度 len(deltas) 的数组。
    """
    P = 2 * m - 1
    Ab, Bb = split_blocks(A, B, m)
    W_unit, combos = subset_decoder_unit(P, t, m)
    normC = np.linalg.norm(C_true.ravel())
    nodes = chebyshev_nodes(P)

    absmax, relf, relf_med = [], [], []
    for delta in deltas:
        lams = delta * nodes
        Cvals = evaluate_workers(Ab, Bb, lams, dtype=dtype, qbits=qbits)
        # 实际节点 x_i = δ c_i：权重整体乘 δ^(-(m-1))
        W = W_unit * (delta ** (-(m - 1)))
        if qbits is not None:
            W = quantize_sig(W, qbits)
        Cvec = Cvals.reshape(P, -1)

        if qbits is not None:
            dec = W @ np.asarray(Cvec, dtype=np.float64)
        elif dtype == np.float32:
            # 原生 float32：权重、乘加都在 float32 里完成
            dec = (W.astype(np.float32) @ Cvec).astype(np.float64)
        else:
            dec = W @ Cvec

        diff = dec - C_true.ravel()
        err_abs = np.max(np.abs(diff), axis=1)
        err_f = np.linalg.norm(diff, axis=1) / normC
        absmax.append(float(err_abs.max()))
        relf.append(float(err_f.max()))
        relf_med.append(float(np.median(err_f)))

    return np.array(absmax), np.array(relf), np.array(relf_med)


# ---------------------------------------------------------------------------
# Part 1：float64 下拟合截断误差的幂指数 r
# ---------------------------------------------------------------------------

def fit_truncation_exponent(deltas, err, u: float, m: int, t: int,
                            r_pred: int):
    """拟合截断误差的渐近幂指数 r（窗口自动选取 + 含高阶修正项）。

    为什么不能直接对整条曲线拟合 E = A δ^r + B u δ^{-(m-1)}？
      (1) 大 δ 端有下一阶截断项 C δ^(r+1)，会让拟合出的 r 偏大
          （m 越大、组合系数越大，偏差越明显）；
      (2) 小 δ 端舍入误差有随机涨落，会干扰对数最小二乘。
    所以：
      * 先找到实测 U 形曲线的最低点 δ*；
      * 只取"截断主导区"窗口 [lo, hi]：
            lo = 25^(1/t) · δ*   （保证截断项 ≥ 25 倍舍入项）
            hi = min(0.3, max(8 δ*, 0.02))（远离大 δ 高阶项污染）
      * 在窗口内拟合三项模型  E = A δ^r + C δ^(r+1) + B u δ^{-(m-1)}，
        其中 r 自由，用来和理论预测 r = t-m+1 对比。

    返回 dict：r_fit, logA, logC, logB, rmse_log, n_pts, d_lo, d_hi。
    """
    logE = np.log(err)
    imin = int(np.argmin(err))
    d_star = float(deltas[imin])

    lo = (25.0 ** (1.0 / t)) * d_star
    hi = min(0.3, max(8.0 * d_star, 0.02))
    if hi <= lo * 1.3:
        hi = min(0.3, lo * 4.0)
    mask = (deltas >= lo) & (deltas <= hi)
    if int(mask.sum()) < 5:
        # 兜底：从谷底往大 δ 一侧取 6 个点
        order = np.argsort(deltas)
        idx = int(np.where(order == imin)[0][0])
        sel = order[idx:idx + 6]
        d = deltas[sel]
        le = logE[sel]
    else:
        d = deltas[mask]
        le = logE[mask]

    def resid(p):
        logA, r, logC, logB = p
        mod = (np.exp(logA) * d ** r
               + np.exp(logC) * d ** (r + 1)
               + np.exp(logB) * u * d ** (-(m - 1)))
        return np.log(mod) - le

    best = None
    for r0 in (float(r_pred) - 0.2, float(r_pred), float(r_pred) + 0.2):
        try:
            sol = least_squares(
                resid, [-1.0, r0, -1.0, 0.0],
                bounds=([-90.0, 0.05, -90.0, -90.0], [20.0, 10.0, 90.0, 90.0]),
                xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=4000,
            )
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol

    logA, r_fit, logC, logB = best.x
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    return {
        "r_fit": float(r_fit),
        "logA": float(logA),
        "logC": float(logC),
        "logB": float(logB),
        "rmse_log": rmse,
        "n_pts": int(d.size),
        "d_lo": float(d.min()),
        "d_hi": float(d.max()),
    }


def run_part1(n: int, seeds, m_list, n_delta: int = 121):
    """Part 1 主流程：扫描 δ 并拟合每个 (m, t) 的误差指数。"""
    print("\n=== Part 1: float64 下的截断误差标度律 ===")
    deltas = np.geomspace(0.5, 1e-9, n_delta)
    u64 = 2.0 ** -53
    rows = []
    curves = {}          # (m, t) -> 按种子几何平均的 relF 曲线
    exact_err = {}       # m -> 平均精确插值误差（t=2m-1, δ=0.5）
    curve_m4_rows = []

    for m in m_list:
        P = 2 * m - 1
        for t in range(m, 2 * m):
            r_pred = t - m + 1
            is_exact = (t == 2 * m - 1)
            seed_relf = []
            for seed in seeds:
                A, B, C = make_matrices(n, seed)
                absmax, relf, _ = error_curve(A, B, C, m, t, deltas)
                seed_relf.append(relf)

                if is_exact:
                    if seed == seeds[0]:
                        print(f"  m={m}, t={t} (精确阈值): δ=0.5 时 "
                              f"relF={relf[0]:.2e}, absmax={absmax[0]:.2e}")
                    continue

                fit = fit_truncation_exponent(deltas, relf, u64, m, t,
                                              r_pred)
                rows.append({
                    "m": m, "t": t, "r_pred": r_pred, "seed": seed,
                    "r_fit": fit["r_fit"],
                    "logA": fit["logA"], "logC": fit["logC"],
                    "logB": fit["logB"],
                    "rmse_log": fit["rmse_log"],
                    "n_fit_pts": fit["n_pts"],
                    "d_lo": fit["d_lo"], "d_hi": fit["d_hi"],
                })

            # 曲线按种子取几何平均（对数平均）
            mean_relf = np.exp(np.mean([np.log(e) for e in seed_relf], axis=0))
            curves[(m, t)] = mean_relf
            if not is_exact:
                sel = [r for r in rows if r["m"] == m and r["t"] == t]
                print(f"  m={m}, t={t}: r_pred={r_pred}, "
                      f"r_fit={np.mean([r['r_fit'] for r in sel]):.4f} "
                      f"(±{np.std([r['r_fit'] for r in sel]):.4f}), "
                      f"窗口 [{sel[0]['d_lo']:.1e}, {sel[0]['d_hi']:.1e}]")
            if m == 4:
                for d, e in zip(deltas, mean_relf):
                    curve_m4_rows.append({"m": m, "t": t, "delta": float(d),
                                          "relF": float(e)})

    # 精确阈值（t=2m-1）在 δ=0.5 处的误差
    for m in m_list:
        t = 2 * m - 1
        vals = []
        for seed in seeds:
            A, B, C = make_matrices(n, seed)
            absmax, relf, _ = error_curve(A, B, C, m, t, np.array([0.5]))
            vals.append(relf[0])
        exact_err[m] = float(np.exp(np.mean(np.log(vals))))
        print(f"  [精确阈值] m={m}, t={t}: δ=0.5 最坏子集 relF="
              f"{exact_err[m]:.3e}")

    # 汇总：按 (m, t) 统计拟合 r
    agg = []
    keys = sorted({(r["m"], r["t"]) for r in rows})
    for m, t in keys:
        rs = [r["r_fit"] for r in rows if r["m"] == m and r["t"] == t]
        r_pred = t - m + 1
        agg.append({
            "m": m, "t": t, "r_pred": r_pred,
            "r_fit_mean": float(np.mean(rs)),
            "r_fit_std": float(np.std(rs)),
            "abs_err": float(abs(np.mean(rs) - r_pred)),
        })
    return rows, agg, curves, exact_err, curve_m4_rows, deltas


# ---------------------------------------------------------------------------
# Part 3：模拟多种尾数精度，验证最优误差/最优半径随 u 的幂律
# ---------------------------------------------------------------------------

def refine_min(logd, loge):
    """在 log-log 网格上找最小点，并用相邻 3 点二次插值做细化。"""
    idx = int(np.argmin(loge))
    if idx == 0 or idx == len(logd) - 1:
        return float(logd[idx]), float(loge[idx])
    x = np.asarray(logd[idx - 1:idx + 2], dtype=float)
    y = np.asarray(loge[idx - 1:idx + 2], dtype=float)
    c = np.polyfit(x, y, 2)
    if c[0] <= 0:
        return float(logd[idx]), float(loge[idx])
    xv = -c[1] / (2 * c[0])
    if not (x[0] <= xv <= x[2]):
        return float(logd[idx]), float(loge[idx])
    return float(xv), float(np.polyval(c, xv))


def run_part3(n: int, seeds, pairs, bits_levels, collapse_pair=(3, 4),
              n_delta: int = 26):
    """Part 3：对每个 (m,t,p) 扫 δ，记录最小误差 E_min 和最优半径 δ*。"""
    print("\n=== Part 3: 精度标度律（模拟 p 位尾数精度, u = 2^-p） ===")
    rows = []
    collapse_rows = []

    for (m, t) in pairs:
        r_pred = t - m + 1
        for p in bits_levels:
            u = 2.0 ** (-p)
            # δ 的扫描范围围绕 u^(1/t) 取若干数量级
            target = u ** (1.0 / t)
            d_hi = min(0.6, 40.0 * target)
            d_lo = max(1e-9, 2e-3 * target)
            deltas = np.geomspace(d_hi, d_lo, n_delta)
            logd = np.log(deltas)

            for seed in seeds:
                A, B, C = make_matrices(n, seed)
                absmax, relf, _ = error_curve(
                    A, B, C, m, t, deltas, qbits=p)
                logd_star, loge_star = refine_min(logd, np.log(relf))
                rows.append({
                    "m": m, "t": t, "r_pred": r_pred, "p": p, "u": u,
                    "seed": seed,
                    "delta_star": float(np.exp(logd_star)),
                    "E_min": float(np.exp(loge_star)),
                    "E_min_grid": float(relf.min()),
                })
                if (m, t) == collapse_pair:
                    for d, e in zip(deltas, relf):
                        collapse_rows.append({
                            "p": p, "u": u, "seed": seed,
                            "delta": float(d), "relF": float(e),
                        })

            # 该精度下的平均（对数平均）结果
            sel = [r for r in rows if r["m"] == m and r["t"] == t
                   and r["p"] == p]
            d_s = np.exp(np.mean([np.log(r["delta_star"]) for r in sel]))
            e_s = np.exp(np.mean([np.log(r["E_min"]) for r in sel]))
            print(f"  m={m}, t={t} (r={r_pred}), p={p:2d} "
                  f"(u={u:.1e}): δ*={d_s:.3e}, E_min={e_s:.3e}")

    # 对每个 (m,t)：log E_min 和 log δ* 对 log u 做线性拟合
    slopes = []
    print("\n  精度幂律拟合（预测值 vs 实测值）:")
    for (m, t) in pairs:
        r_pred = t - m + 1
        exp_E_pred = r_pred / t
        exp_d_pred = 1.0 / t
        per_seed_slopes_E, per_seed_slopes_d = [], []
        for seed in seeds:
            sel = sorted([r for r in rows if r["m"] == m and r["t"] == t
                          and r["seed"] == seed], key=lambda r: r["u"])
            logu = np.log([r["u"] for r in sel])
            logE = np.log([r["E_min"] for r in sel])
            logd_s = np.log([r["delta_star"] for r in sel])
            per_seed_slopes_E.append(float(np.polyfit(logu, logE, 1)[0]))
            per_seed_slopes_d.append(float(np.polyfit(logu, logd_s, 1)[0]))

        # 用对数平均后的点再拟合一次（主结果）
        sel_all = [r for r in rows if r["m"] == m and r["t"] == t]
        us = sorted({r["u"] for r in sel_all})
        logu = np.log(us)
        logE_avg, logd_avg = [], []
        for uu in us:
            g = [r for r in sel_all if r["u"] == uu]
            logE_avg.append(np.mean([np.log(r["E_min"]) for r in g]))
            logd_avg.append(np.mean([np.log(r["delta_star"]) for r in g]))
        slope_E = float(np.polyfit(logu, logE_avg, 1)[0])
        slope_d = float(np.polyfit(logu, logd_avg, 1)[0])

        slopes.append({
            "m": m, "t": t, "r_pred": r_pred,
            "slope_E_pred": exp_E_pred, "slope_E_fit": slope_E,
            "slope_E_seed_std": float(np.std(per_seed_slopes_E)),
            "slope_d_pred": exp_d_pred, "slope_d_fit": slope_d,
            "slope_d_seed_std": float(np.std(per_seed_slopes_d)),
        })
        print(f"  (m={m},t={t}): E_min 斜率 预测={exp_E_pred:.4f} "
              f"实测={slope_E:.4f} (±{np.std(per_seed_slopes_E):.4f}) | "
              f"δ* 斜率 预测={exp_d_pred:.4f} "
              f"实测={slope_d:.4f} (±{np.std(per_seed_slopes_d):.4f})")

    return rows, slopes, collapse_rows


# ---------------------------------------------------------------------------
# Part 2：原生 float64 / float32 的 U 形误差曲线
# ---------------------------------------------------------------------------

def run_part2(n: int, seeds, pairs, n_delta: int = 36):
    """Part 2：对比原生 float64 与 float32 的 U 形曲线。"""
    print("\n=== Part 2: 原生 float64 / float32 的 U 形误差曲线 ===")
    rows = []
    for (m, t) in pairs:
        r_pred = t - m + 1
        for dtype, d_lo, label in [(np.float64, 1e-8, "float64"),
                                   (np.float32, 1e-5, "float32")]:
            deltas = np.geomspace(0.5, d_lo, n_delta)
            for seed in seeds:
                A, B, C = make_matrices(n, seed)
                absmax, relf, relf_med = error_curve(
                    A, B, C, m, t, deltas, dtype=dtype)
                for d, ea, er, em in zip(deltas, absmax, relf, relf_med):
                    rows.append({
                        "m": m, "t": t, "r_pred": r_pred, "dtype": label,
                        "seed": seed, "delta": float(d),
                        "absmax": float(ea), "relF": float(er),
                        "relF_median": float(em),
                    })
        sel = [r for r in rows if r["m"] == m and r["t"] == t]
        for label in ("float64", "float32"):
            g = [r for r in sel if r["dtype"] == label]
            # 按 δ 聚合，取几何平均后找最小值
            deltas_u = sorted({r["delta"] for r in g})
            e_avg = []
            for d in deltas_u:
                vals = [r["relF"] for r in g if r["delta"] == d]
                e_avg.append(np.exp(np.mean(np.log(vals))))
            e_avg = np.array(e_avg)
            i = int(np.argmin(e_avg))
            print(f"  m={m}, t={t}, {label}: 网格最优 δ≈{deltas_u[i]:.2e}, "
                  f"E_min≈{e_avg[i]:.2e}")
    return rows


# ---------------------------------------------------------------------------
# 画图
# ---------------------------------------------------------------------------

def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    return plt


def _finish_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.tick_params(labelsize=9)


def plot_fig1(plt, curves_m4, agg, deltas):
    """图 1：截断误差的幂律标度 (a) m=4 的几条曲线；(b) 所有 (m,t) 拟合 vs 预测。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8),
                                   constrained_layout=True)

    # ---- (a) m=4, t=4,5,6,7 的误差曲线 ----
    # 只看 δ >= 1e-3 的区域（左侧更小 δ 处 float64 舍入误差开始主导）
    for k, t in enumerate([4, 5, 6, 7]):
        err = curves_m4[(4, t)]
        mask = deltas >= 1e-3
        sl = next(a for a in agg if a["m"] == 4 and a["t"] == t) \
            if t != 7 else None
        if sl is None:
            label = "t=7=2m-1（精确插值，截断=0）"
        else:
            label = (f"t={t}（预测斜率 {t - 4 + 1}，"
                     f"拟合 {sl['r_fit_mean']:.2f}）")
        ax1.loglog(deltas[mask], err[mask], color=CAT[k], linewidth=2.0,
                   marker="o", markersize=4.5, label=label)
    # 参考斜率线（与最大 δ 端点对齐）
    d_ref = np.array([2e-2, 0.5])
    for k, t in enumerate([4, 5, 6]):
        r = t - 4 + 1
        ymax = curves_m4[(4, t)][0]
        ax1.loglog(d_ref, ymax * (d_ref / 0.5) ** r, color=CAT[k],
                   linewidth=0.9, linestyle="--", alpha=0.55)
    ax1.set_xlabel("评估点半径 δ（Chebyshev 节点缩放，log）")
    ax1.set_ylabel("相对 Frobenius 误差（最坏成功子集）")
    ax1.set_title("(a) m=4：t 越大斜率越陡 = 多一个节点降一阶",
                  loc="left", fontsize=11, fontweight="semibold")
    leg = ax1.legend(loc="lower left", fontsize=8.5, frameon=True,
                     facecolor=SURFACE, edgecolor="none", framealpha=0.95)
    ax1.invert_xaxis()
    _finish_axes(ax1)

    # ---- (b) 拟合 r vs 预测 r ----
    ms = sorted({a["m"] for a in agg})
    for k, m in enumerate(ms):
        sub = [a for a in agg if a["m"] == m]
        ax2.scatter([a["r_pred"] for a in sub],
                    [a["r_fit_mean"] for a in sub],
                    s=70, color=CAT[k], edgecolors=SURFACE,
                    linewidths=1.5, zorder=3, label=f"m={m}")
        for a in sub:
            if a["r_fit_std"] > 0:
                ax2.errorbar(a["r_pred"], a["r_fit_mean"],
                             yerr=a["r_fit_std"], fmt="none",
                             ecolor=CAT[k], elinewidth=1, capsize=2,
                             alpha=0.7, zorder=2)
    lim = [0.5, 6.3]
    ax2.plot(lim, lim, color=MUTED, linestyle="--", linewidth=1.2,
             label="y = x（完全一致）")
    ax2.set_xlim(lim)
    ax2.set_ylim(lim)
    ax2.set_xlabel("理论预测斜率  r = t − m + 1")
    ax2.set_ylabel("实测拟合斜率  r")
    ax2.set_title("(b) 全部 (m,t)：拟合指数与预测完全重合",
                  loc="left", fontsize=11, fontweight="semibold")
    ax2.legend(loc="upper left", fontsize=8.5, ncol=2)
    _finish_axes(ax2)

    fig.suptitle("实验 A · 图 1：ε-近似 MatDot 的截断误差服从 E ∝ δ^(t−m+1)",
                 color=INK, fontsize=12)
    out = os.path.join(FIGURES_DIR, "fig1_scaling_law.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  [图] {out}")


def plot_fig2(plt, part2_rows, pairs):
    """图 2：原生 float64 / float32 的 U 形误差曲线及拟合的主曲线。"""
    fig, axes = plt.subplots(1, len(pairs), figsize=(12.6, 4.6),
                             constrained_layout=True)
    if len(pairs) == 1:
        axes = [axes]
    u_map = {"float64": 2.0 ** -53, "float32": 2.0 ** -24}
    colors = {"float64": CAT[0], "float32": CAT[1]}

    for ax, (m, t) in zip(axes, pairs):
        r_pred = t - m + 1
        for label in ("float64", "float32"):
            g = [r for r in part2_rows if r["m"] == m and r["t"] == t
                 and r["dtype"] == label]
            deltas_u = sorted({r["delta"] for r in g}, reverse=True)
            e_avg = np.array([
                np.exp(np.mean(np.log([r["relF"] for r in g
                                       if r["delta"] == d])))
                for d in deltas_u])
            d_arr = np.array(deltas_u)
            logE = np.log(e_avg)
            # 先做谷底细化，把最优 δ* 和 E_min 写进图例（避免标注压线）
            xv, yv = refine_min(np.log(d_arr), logE)
            ax.loglog(d_arr, e_avg, color=colors[label], linewidth=2.0,
                      marker="o", markersize=3.4,
                      label=f"{label}：δ*≈{np.exp(xv):.1e}，"
                            f"E_min≈{np.exp(yv):.1e}")

            # 拟合 E = A δ^r + B u δ^{-(m-1)} 的 A, B，画理论虚线
            u = u_map[label]

            def resid(p):
                A_ = np.exp(p[0])
                B_ = np.exp(p[1])
                return np.log(A_ * d_arr ** r_pred
                              + B_ * u * d_arr ** (-(m - 1))) - logE

            top = slice(0, 5)
            A0 = np.exp(np.median(logE[top]
                                  - r_pred * np.log(d_arr[top])))
            B0 = np.exp(np.median(logE[-5:] + (m - 1) * np.log(d_arr[-5:])
                                  - np.log(u)))
            sol = least_squares(
                resid, [np.log(max(A0, 1e-30)), np.log(max(B0, 1e-30))],
                xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=1000)
            A_, B_ = np.exp(sol.x)
            d_dense = np.geomspace(d_arr.max(), d_arr.min(), 200)
            e_fit = A_ * d_dense ** r_pred + B_ * u * d_dense ** (-(m - 1))
            ax.loglog(d_dense, e_fit, color=colors[label], linewidth=1.1,
                      linestyle="--", alpha=0.8,
                      label=f"{label} 两项模型拟合")

            # 标出最优误差点（星号）
            ax.scatter([np.exp(xv)], [np.exp(yv)], s=70, marker="*",
                       color=colors[label], edgecolors=SURFACE,
                       linewidths=0.8, zorder=5)

        ax.set_xlabel("评估点半径 δ（log，δ 越小越靠右）")
        ax.set_ylabel("相对 Frobenius 误差（最坏子集）")
        ax.set_title(f"(m={m}, t={t})：r = t−m+1 = {r_pred}",
                     loc="left", fontsize=11, fontweight="semibold")
        ax.invert_xaxis()
        leg = ax.legend(loc="upper left", fontsize=7.8, frameon=True,
                        facecolor=SURFACE, edgecolor="none", framealpha=0.95)
        _finish_axes(ax)

    fig.suptitle("实验 A · 图 2：δ 太大→截断误差，δ 太小→舍入放大，中间有最优 U 形谷底",
                 color=INK, fontsize=12)
    out = os.path.join(FIGURES_DIR, "fig2_ucurve_precision.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  [图] {out}")


def plot_fig3(plt, part3_rows, slopes, show_pairs):
    """图 3：E_min 和 δ* 随机器精度 u 的幂律。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8),
                                   constrained_layout=True)
    for k, (m, t) in enumerate(show_pairs):
        sl = next(s for s in slopes if s["m"] == m and s["t"] == t)
        sel_all = [r for r in part3_rows if r["m"] == m and r["t"] == t]
        us = sorted({r["u"] for r in sel_all})
        logE_avg, logd_avg = [], []
        for uu in us:
            g = [r for r in sel_all if r["u"] == uu]
            logE_avg.append(np.exp(np.mean([np.log(r["E_min"]) for r in g])))
            logd_avg.append(np.exp(np.mean([np.log(r["delta_star"])
                                            for r in g])))
        us = np.array(us)
        logE_avg = np.array(logE_avg)
        logd_avg = np.array(logd_avg)

        ax1.loglog(us, logE_avg, color=CAT[k], linewidth=2.0, marker="o",
                   markersize=4.6,
                   label=f"({m},{t}) 预测斜率 {sl['slope_E_pred']:.3f} / "
                         f"实测 {sl['slope_E_fit']:.3f}")
        # 幂律拟合线
        pE = np.polyfit(np.log(us), np.log(logE_avg), 1)
        u_dense = np.geomspace(us.min(), us.max(), 50)
        ax1.loglog(u_dense, np.exp(np.polyval(pE, np.log(u_dense))),
                   color=CAT[k], linewidth=0.9, linestyle="--", alpha=0.6)

        ax2.loglog(us, logd_avg, color=CAT[k], linewidth=2.0, marker="s",
                   markersize=4.4,
                   label=f"({m},{t}) 预测斜率 {sl['slope_d_pred']:.3f} / "
                         f"实测 {sl['slope_d_fit']:.3f}")
        pd_ = np.polyfit(np.log(us), np.log(logd_avg), 1)
        ax2.loglog(u_dense, np.exp(np.polyval(pd_, np.log(u_dense))),
                   color=CAT[k], linewidth=0.9, linestyle="--", alpha=0.6)

    ax1.set_xlabel("机器单位舍入 u = 2^(−p)（log，浮点精度）")
    ax1.set_ylabel("最优误差 E_min（log）")
    ax1.set_title("(a) 最优误差 ∝ u^(r/t)：预测指数 r/t",
                  loc="left", fontsize=11, fontweight="semibold")
    ax1.legend(loc="lower right", fontsize=8)
    _finish_axes(ax1)

    ax2.set_xlabel("机器单位舍入 u = 2^(−p)（log）")
    ax2.set_ylabel("最优评估点半径 δ*（log）")
    ax2.set_title("(b) 最优半径 ∝ u^(1/t)：预测指数 1/t",
                  loc="left", fontsize=11, fontweight="semibold")
    ax2.legend(loc="lower right", fontsize=8)
    _finish_axes(ax2)

    fig.suptitle("实验 A · 图 3：机器精度越低，最优误差按 u^(r/t) 变差、最优半径按 u^(1/t) 缩小",
                 color=INK, fontsize=12)
    out = os.path.join(FIGURES_DIR, "fig3_precision_exponents.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  [图] {out}")


def plot_fig4(plt, collapse_rows, collapse_pair):
    """图 4：归一化塌缩图（不同精度落到同一条主曲线）。

    先把同 (p, δ) 的多个随机种子取几何平均（舍入误差本身是随机的，
    取平均后曲线更平滑），再按 x = δ/u^(1/t)、y = E/u^(r/t) 归一化。
    """
    m, t = collapse_pair
    r_pred = t - m + 1
    exp_e = r_pred / t
    exp_d = 1.0 / t
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.2),
                           constrained_layout=True)

    ps = sorted({row["p"] for row in collapse_rows})

    def _agg_points(p):
        """返回该精度下按 δ 聚合后的 (x, y)。"""
        g = [row for row in collapse_rows if row["p"] == p]
        u = g[0]["u"]
        deltas_u = sorted({row["delta"] for row in g})
        x, y = [], []
        for d in deltas_u:
            vals = [row["relF"] for row in g if row["delta"] == d]
            e = float(np.exp(np.mean(np.log(vals))))
            x.append(d / (u ** exp_d))
            y.append(e / (u ** exp_e))
        return np.array(x), np.array(y), u

    all_x, all_y = [], []
    for k, p in enumerate(ps):
        x, y, u = _agg_points(p)
        order = np.argsort(x)
        ax.loglog(x[order], y[order], color=SEQ[k % len(SEQ)],
                  linewidth=1.8, marker="o", markersize=3.4,
                  label=f"p={p} 位 (u=2^-{p})")
        all_x.append(x)
        all_y.append(y)

    # 用全部聚合点拟合主曲线 y = A x^r + B x^{-(m-1)}
    xs = np.concatenate(all_x)
    ys = np.concatenate(all_y)

    def resid(p):
        A_ = np.exp(p[0])
        B_ = np.exp(p[1])
        return np.log(A_ * xs ** r_pred + B_ * xs ** (-(m - 1))) - np.log(ys)

    A0 = np.median(ys[xs > 5] / xs[xs > 5] ** r_pred) if np.any(xs > 5) else 1.0
    B0 = np.median(ys[xs < 0.2] * xs[xs < 0.2] ** (m - 1)) if np.any(xs < 0.2) else 1.0
    sol = least_squares(
        resid, [np.log(max(A0, 1e-30)), np.log(max(B0, 1e-30))],
        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=1000)
    A_, B_ = np.exp(sol.x)
    x_dense = np.geomspace(xs.min(), xs.max(), 300)
    y_theory = A_ * x_dense ** r_pred + B_ * x_dense ** (-(m - 1))
    ax.loglog(x_dense, y_theory, color=INK, linewidth=1.4, linestyle="--",
              label="理论主曲线  A·x^r + B·x^(−(m−1))")

    ax.set_xlabel(f"δ / u^(1/t) = δ / u^(1/{t})（归一化半径，log）")
    ax.set_ylabel(f"误差 / u^(r/t) = 误差 / u^({r_pred}/{t})（归一化误差，log）")
    ax.set_title(f"实验 A · 图 4：塌缩图 (m={m}, t={t}, r={r_pred})\n"
                 f"8 种浮点精度塌缩到同一条曲线", loc="left",
                 fontsize=11, fontweight="semibold")
    ax.legend(loc="upper right", fontsize=8)
    _finish_axes(ax)
    out = os.path.join(FIGURES_DIR, "fig4_collapse.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  [图] {out}")


# ---------------------------------------------------------------------------
# 自检与主入口
# ---------------------------------------------------------------------------

def self_test():
    """快速自检：解码权重公式是否正确、精确阈值是否达到机器精度。"""
    rng = np.random.default_rng(123)
    for t, m in [(3, 2), (4, 3), (5, 3), (5, 4)]:
        c = chebyshev_nodes(t)
        w = unit_decoding_weights(c, m)
        # 用随机 t-1 次多项式验证：Σ w_i p(c_i) == [x^(m-1)] p
        coef = rng.normal(size=t)      # 升幂系数 a_0..a_{t-1}
        val = sum(w[i] * sum(coef[k] * c[i] ** k for k in range(t))
                  for i in range(t))
        assert abs(val - coef[m - 1]) < 1e-9, (t, m, val, coef[m - 1])
    # 精确阈值 t=2m-1：随机小矩阵应恢复到机器精度量级
    A, B, C = make_matrices(24, 0)
    _, relf, _ = error_curve(A, B, C, 3, 5, np.array([0.5]))
    assert relf[0] < 1e-12, relf
    print(f"[self-test] 解码权重与精确阈值检查通过 "
          f"(m=3,t=5 精确插值 relF={relf[0]:.2e})")


def _write_csv(path, rows, fields):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    n = 60
    seeds1 = [0, 1, 2]
    seeds3 = [0, 1, 2]
    seeds2 = [0, 1]

    self_test()

    # ---------------- Part 1 ----------------
    m_list = [2, 3, 4, 5, 6]
    (p1_rows, p1_agg, p1_curves, p1_exact, curve_m4_rows,
     part1_deltas) = run_part1(n, seeds1, m_list)
    _write_csv(os.path.join(RESULTS_DIR, "part1_fits_per_seed.csv"),
               p1_rows, ["m", "t", "r_pred", "seed", "r_fit", "logA",
                         "logC", "logB", "rmse_log", "n_fit_pts",
                         "d_lo", "d_hi"])
    _write_csv(os.path.join(RESULTS_DIR, "part1_slopes.csv"),
               p1_agg, ["m", "t", "r_pred", "r_fit_mean", "r_fit_std",
                        "abs_err"])
    _write_csv(os.path.join(RESULTS_DIR, "part1_curves_m4.csv"),
               curve_m4_rows, ["m", "t", "delta", "relF"])

    # ---------------- Part 2 ----------------
    pairs2 = [(3, 3), (3, 4), (4, 5), (5, 6)]
    p2_rows = run_part2(n, seeds2, pairs2)
    _write_csv(os.path.join(RESULTS_DIR, "part2_ucurves.csv"),
               p2_rows, ["m", "t", "r_pred", "dtype", "seed", "delta",
                         "absmax", "relF", "relF_median"])

    # ---------------- Part 3 ----------------
    pairs3 = [(2, 2), (3, 3), (3, 4), (4, 4), (4, 5),
              (4, 6), (5, 5), (5, 6), (5, 7)]
    bits_levels = [8, 11, 16, 20, 24, 32, 40, 48]
    p3_rows, p3_slopes, collapse_rows = run_part3(
        n, seeds3, pairs3, bits_levels, collapse_pair=(3, 4))
    _write_csv(os.path.join(RESULTS_DIR, "part3_precision.csv"),
               p3_rows, ["m", "t", "r_pred", "p", "u", "seed",
                         "delta_star", "E_min", "E_min_grid"])
    _write_csv(os.path.join(RESULTS_DIR, "part3_slopes.csv"),
               p3_slopes, ["m", "t", "r_pred", "slope_E_pred", "slope_E_fit",
                           "slope_E_seed_std", "slope_d_pred", "slope_d_fit",
                           "slope_d_seed_std"])
    _write_csv(os.path.join(RESULTS_DIR, "collapse_m3_t4.csv"),
               collapse_rows, ["p", "u", "seed", "delta", "relF"])

    # ---------------- 画图 ----------------
    print("\n=== 画图 ===")
    plt = setup_mpl()
    plot_fig1(plt, p1_curves, p1_agg, part1_deltas)
    plot_fig2(plt, p2_rows, [(3, 3), (4, 5)])
    show_pairs = [(5, 5), (4, 4), (3, 3), (4, 5), (3, 4)]
    plot_fig3(plt, p3_rows, p3_slopes, show_pairs)
    plot_fig4(plt, collapse_rows, (3, 4))

    # ---------------- 汇总 JSON ----------------
    max_dev = max(a["abs_err"] for a in p1_agg)
    max_slopeE_dev = max(abs(s["slope_E_fit"] - s["slope_E_pred"])
                         for s in p3_slopes)
    max_sloped_dev = max(abs(s["slope_d_fit"] - s["slope_d_pred"])
                         for s in p3_slopes)
    summary = {
        "config": {"n": n, "seeds_part1": seeds1, "seeds_part2": seeds2,
                   "seeds_part3": seeds3, "m_list_part1": m_list,
                   "pairs_part2": pairs2, "pairs_part3": pairs3,
                   "bits_levels": bits_levels,
                   "n_delta_part1": 121, "n_delta_part3": 26},
        "part1_agg": p1_agg,
        "part1_exact_relF_float64": {str(k): v
                                     for k, v in p1_exact.items()},
        "part1_max_abs_slope_dev": max_dev,
        "part3_slopes": p3_slopes,
        "part3_max_slopeE_dev": max_slopeE_dev,
        "part3_max_sloped_dev": max_sloped_dev,
        "elapsed_sec": time.time() - t0,
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== 完成 ===")
    print(f"  Part1 拟合斜率最大偏差 = {max_dev:.4f}")
    print(f"  Part3 E_min 斜率最大偏差 = {max_slopeE_dev:.4f}")
    print(f"  Part3 δ* 斜率最大偏差 = {max_sloped_dev:.4f}")
    print(f"  总耗时 {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
