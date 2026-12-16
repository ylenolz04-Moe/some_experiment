"""梯度编码的 multiprocessing 仿真（ICML 2017）。

进程结构
--------
                     每个 worker 一个任务队列          共享结果队列
    master 进程     ----------------------------->  worker 0  -----------+
                    <-----------------------------------------------------+
                    ...                              worker n-1 ----------+

每轮 master 把当前模型 beta 广播给全部 n 个 worker。
worker i 计算编码后的 partial gradient

    y_i = sum_j B[i, j] * G_j

其中 G_j 是数据分区 j 的梯度，supp(B[i, :]) 是 worker i 负责的分区集合。
master 只等 n - s 个结果，用 B[alive].T a = 1 解出解码系数，
合成完整梯度，做一步梯度下降，然后进入下一轮。
每轮有 s 个 worker 被 time.sleep 人为拖慢，用来模拟 straggler。

方案
----
  naive  : B = I，等待全部 n 个 worker          （不容忍 straggler）
  ignore : B = I，等 n-s 个并直接相加            （有偏；论文基线）
  frac   : B = B_frac，等 n-s 个后解码           （要求 n % (s+1) == 0）
  cyc    : B = B_cyc， 等 n-s 个后解码           （任意 s < n）

运行示例
--------
    python gc_mp_demo.py --n 6 --s 2 --iters 40 --delay 0.4
    python gc_mp_demo.py --n 6 --s 2 --data hetero   # 关键分区
    python gc_mp_demo.py --n 7 --s 2                 # 只能用 cyclic

Windows 下 multiprocessing 使用 "spawn" 启动方式：worker 代码必须位于
模块顶层（本文件满足），入口需要 if __name__ == "__main__" 保护（见文件末尾）。
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import time

import numpy as np

from gc_core import (
    cyclic_repetition_matrix,
    decode_for_alive,
    fractional_repetition_matrix,
)

SCHEME_ORDER = ["naive", "ignore", "frac", "cyc"]
COLORS = {
    "naive": "#2a78d6",   # 通过校验的分类色，浅色模式
    "ignore": "#eb6834",
    "frac": "#1baf7a",
    "cyc": "#eda100",
}
LINESTYLES = {"naive": "-", "ignore": "--", "frac": "-.", "cyc": ":"}
# 图例中使用的方案中文说明
SCHEME_LABELS = {
    "naive": "naive（等待全部）",
    "ignore": "ignore（忽略慢节点）",
    "frac": "frac（分数重复编码）",
    "cyc": "cyc（循环重复编码）",
}
DATA_LABELS = {"iid": "同分布 iid", "hetero": "异构 hetero"}

# 图表基础色（来自通过校验的参考色板）
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


# ---------------------------------------------------------------------------
# Worker 进程
# ---------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    # 数值稳定的 logistic 函数
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _worker_main(worker_id, task_q, result_q, current_round, X, y, d, blocks):
    """常驻 worker：取 (round, beta, delay)，回传编码后的梯度。

    `blocks` 是 B 第 worker_id 行拆出的 (分区索引, 系数) 列表。
    过期轮次（master 已经进入下一轮）直接丢弃、不做计算，
    这样慢 worker 不会形成越来越长的任务积压。
    """
    while True:
        task = task_q.get()
        if task is None:                       # 关闭信号
            return
        round_id, beta, delay = task
        if round_id < current_round.value:     # 过期轮次：跳过计算
            continue
        if delay > 0.0:
            time.sleep(delay)                  # 模拟 straggler 的延迟
        grad = np.zeros_like(beta)
        for idx, coef in blocks:
            r = _sigmoid(X[idx] @ beta) - y[idx]
            grad += coef * (X[idx].T @ r)
        grad /= d                              # 各分区梯度之和等于全量平均梯度
        result_q.put((round_id, worker_id, grad))   # 回传编码梯度


# ---------------------------------------------------------------------------
# master 端辅助函数
# ---------------------------------------------------------------------------

def make_dataset(n: int, d: int, p: int, seed: int, mode: str,
                 critical: int = 0):
    """合成 logistic 回归数据，并切成 n 份分区。

    iid    : 每个分区都是同一分布的独立同分布样本。
    hetero : 关键分区 `critical` 的标签规则依赖特征 0，其他分区的标签
             依赖特征 1，且特征 0 被置零。系统性忽略关键分区的模型
             学不到它的规则——这正是论文讨论 'ignore stragglers'
             基线时所说的数据不均衡场景。
    """
    rng = np.random.default_rng(seed)
    partition_indices = np.array_split(np.arange(d), n)
    X = rng.normal(size=(d, p))
    y = np.zeros(d)

    if mode == "iid":
        # 随机挑一个方向，把两类样本沿该方向平移，形成线性结构
        direction = rng.normal(size=p)
        direction /= np.linalg.norm(direction)
        for idx in partition_indices:
            y[idx] = (rng.random(len(idx)) < 0.5).astype(float)
        X += (2.0 * y - 1.0)[:, None] * (1.2 * direction)
    elif mode == "hetero":
        for k, idx in enumerate(partition_indices):
            if k == critical:
                # 关键分区：由特征 0 决定标签
                X[idx, 0] = rng.normal(size=len(idx))
                y[idx] = (X[idx, 0] > 0.0).astype(float)
            else:
                # 其他分区：特征 0 关闭，由特征 1 决定标签
                X[idx, 0] = 0.0
                y[idx] = (X[idx, 1] > 0.0).astype(float)
    else:
        raise ValueError(f"unknown data mode: {mode}")
    return X, y, partition_indices


def logistic_loss(beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """全量数据上的平均 logistic 损失。"""
    z = X @ beta
    return float(np.mean(np.logaddexp(0.0, -(2.0 * y - 1.0) * z)))


def build_scheme_matrix(scheme: str, n: int, s: int, seed: int) -> np.ndarray:
    """返回各方案对应的编码矩阵 B。"""
    if scheme in ("naive", "ignore"):
        return np.eye(n)
    if scheme == "frac":
        return fractional_repetition_matrix(n, s)
    if scheme == "cyc":
        return cyclic_repetition_matrix(n, s,
                                        np.random.default_rng(seed + 2027))
    raise ValueError(scheme)


def worker_blocks(B: np.ndarray, partition_indices):
    """把 B 的第 w 行翻译成 [(分区索引, 系数), ...]。"""
    blocks = []
    for w in range(B.shape[0]):
        nz = np.flatnonzero(np.abs(B[w]) > 1e-12)
        blocks.append([(partition_indices[j], float(B[w, j])) for j in nz])
    return blocks


def straggler_schedule(n: int, s: int, iters: int, seed: int, mode: str):
    """生成每轮的 straggler 集合（所有方案共用同一份 schedule）。

    fixed  : 每轮都是同一批 s 个 worker 慢，对应论文观察到的
             “同一批 EC2 机器持续偏慢”，会让 'ignore' 系统性丢掉
             同样的分区（梯度有偏）。
    rotate : 每轮重新随机选人（丢数据是无偏的）。
    """
    rng = np.random.default_rng(seed + 12345)
    if mode == "fixed":
        fixed = set(rng.choice(n, size=s, replace=False).tolist())
        return [fixed for _ in range(iters)]
    return [set(rng.choice(n, size=s, replace=False).tolist())
            for _ in range(iters)]


# ---------------------------------------------------------------------------
# 用同一份数据、同一套 schedule 跑完一种方案
# ---------------------------------------------------------------------------

def run_scheme(scheme: str, args, data, schedule):
    """跑完一种方案的全部训练轮次，返回每轮指标。"""
    X, y, partition_indices = data
    d, p = X.shape
    n, s = args.n, args.s

    B = build_scheme_matrix(scheme, n, s, args.seed)
    blocks = worker_blocks(B, partition_indices)
    need = n if scheme == "naive" else n - s   # naive 等全部，其余等 n-s 个

    ctx = mp.get_context("spawn")              # Windows 下的标准启动方式
    result_q = ctx.Queue()
    current_round = ctx.Value("i", -1)

    task_qs, procs = [], []
    for w in range(n):
        q = ctx.Queue()
        proc = ctx.Process(
            target=_worker_main,
            args=(w, q, result_q, current_round, X, y, d, blocks[w]),
            daemon=True,
        )
        proc.start()
        task_qs.append(q)
        procs.append(proc)

    model = np.zeros(p)
    hist = {"scheme": scheme, "iter_time": [], "loss": [],
            "grad_err": [], "stale": 0}
    try:
        for it in range(args.iters):
            t0 = time.perf_counter()
            current_round.value = it
            slow = schedule[it]
            for w in range(n):
                delay = args.delay if w in slow else 0.0
                task_qs[w].put((it, model.copy(), delay))

            received, alive = [], []
            while len(received) < need:
                try:
                    rid, wid, grad = result_q.get(timeout=args.timeout)
                except queue.Empty:
                    raise RuntimeError(
                        f"[{scheme}] timed out waiting for results "
                        f"({len(received)}/{need})"
                    )
                if rid != it:               # 迟到的旧轮次结果
                    hist["stale"] += 1
                    continue
                received.append(grad)
                alive.append(wid)

            Y = np.stack(received)
            if scheme in ("frac", "cyc"):
                a = decode_for_alive(B, alive)   # B[alive].T a = 1
                grad = a @ Y
            else:
                grad = Y.sum(axis=0)             # naive / ignore：直接相加

            t_iter = time.perf_counter() - t0

            # 仅用于诊断：用更新前的模型计算真实完整梯度
            true_grad = (X.T @ (_sigmoid(X @ model) - y)) / d
            rel_err = float(np.linalg.norm(grad - true_grad)
                            / max(np.linalg.norm(true_grad), 1e-12))

            model -= args.lr * grad
            loss = logistic_loss(model, X, y)

            hist["iter_time"].append(t_iter)
            hist["loss"].append(loss)
            hist["grad_err"].append(rel_err)
            print(f"  [{scheme:>6}] it {it + 1:02d}/{args.iters}  "
                  f"t={t_iter:6.3f}s  loss={loss:.4f}  "
                  f"grad_err={rel_err:.1e}")
    finally:
        # 让队列里剩下的任务全部过期，然后通知 worker 退出
        current_round.value = args.iters + 1_000_000
        for q in task_qs:
            q.put(None)
        for proc in procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
        result_q.close()

    return hist


# ---------------------------------------------------------------------------
# 结果汇总与绘图
# ---------------------------------------------------------------------------

def print_summary(results) -> None:
    """打印每个方案的耗时、最终 loss 和梯度误差。"""
    print("\nSummary")
    print(f"  {'scheme':>7} {'mean it (s)':>12} {'total (s)':>10} "
          f"{'final loss':>11} {'mean grad err':>14}")
    for r in results:
        print(f"  {r['scheme']:>7} "
              f"{np.mean(r['iter_time']):12.4f} "
              f"{np.sum(r['iter_time']):10.3f} "
              f"{r['loss'][-1]:11.4f} "
              f"{np.mean(r['grad_err']):14.1e}")


def plot_results(results, args, path: str) -> None:
    """画出“每轮平均耗时”和“loss vs 墙钟时间（对数轴）”两联图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        # 优先使用支持中文的字体（Windows 自带微软雅黑/黑体）
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Segoe UI",
                            "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,   # 避免中文字体下负号显示为方块
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    names = [r["scheme"] for r in results]
    means = [float(np.mean(r["iter_time"])) for r in results]
    bars = ax1.bar(names, means, width=0.55,
                   color=[COLORS[n] for n in names])
    for bar, m in zip(bars, means):
        ax1.annotate(f"{m:.3f}",
                     (bar.get_x() + bar.get_width() / 2,
                      bar.get_height()),
                     xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", color=INK_2, fontsize=9)
    ax1.set_title("平均每轮耗时", loc="left", fontsize=11,
                  fontweight="semibold")
    ax1.set_ylabel("秒")
    ax1.set_ylim(0, max(means) * 1.2 if max(means) > 0 else 1.0)
    ax1.set_axisbelow(True)
    ax1.grid(False)
    ax1.grid(axis="y", color=GRID, linewidth=0.8)

    for r in results:
        t = np.cumsum(r["iter_time"])
        ax2.plot(t, r["loss"], color=COLORS[r["scheme"]], linewidth=2.0,
                 linestyle=LINESTYLES[r["scheme"]],
                 label=SCHEME_LABELS.get(r["scheme"], r["scheme"]))
    ax2.set_title("训练损失随墙钟时间变化（对数坐标）", loc="left",
                  fontsize=11, fontweight="semibold")
    ax2.set_xlabel("墙钟时间 / 秒（对数坐标）")
    ax2.set_ylabel("logistic 损失")
    ax2.set_xscale("log")   # 否则 1ms 的编码方案会被 400ms 的 naive 压成竖线
    ax2.set_axisbelow(True)
    ax2.grid(False)
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.legend(loc="upper right")

    fig.suptitle(f"梯度编码演示  ·  n={args.n}, s={args.s}, "
                 f"数据={DATA_LABELS.get(args.data, args.data)}, "
                 f"延迟={args.delay} 秒",
                 color=INK, fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main() -> None:
    """解析参数、准备数据与 schedule，依次运行各方案并输出结果。"""
    parser = argparse.ArgumentParser(
        description="Master/worker simulation of gradient coding with "
                    "multiprocessing.")
    parser.add_argument("--n", type=int, default=6, help="number of workers")
    parser.add_argument("--s", type=int, default=2, help="stragglers per round")
    parser.add_argument("--d", type=int, default=20000, help="samples")
    parser.add_argument("--p", type=int, default=20, help="features")
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--delay", type=float, default=0.4,
                        help="extra sleep (s) for each straggler per round")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--data", choices=["iid", "hetero"], default="iid")
    parser.add_argument("--stragglers", choices=["fixed", "rotate"],
                        default="fixed")
    parser.add_argument("--schemes", default="naive,ignore,frac,cyc")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default="gc_mp_demo.png")
    args = parser.parse_args()

    n, s = args.n, args.s
    if not (1 <= s < n):
        parser.error("need 1 <= s < n")
    if args.d <= n:
        parser.error("--d must be larger than --n")

    requested = [x.strip() for x in args.schemes.split(",") if x.strip()]
    unknown = [x for x in requested if x not in SCHEME_ORDER]
    if unknown:
        parser.error(f"unknown scheme(s): {unknown}")
    schemes = [x for x in SCHEME_ORDER if x in requested]
    if "frac" in schemes and n % (s + 1) != 0:
        print(f"[skip] frac: n={n} is not divisible by s+1={s + 1}; "
              f"use 'cyc' instead.")
        schemes.remove("frac")

    schedule = straggler_schedule(
        n, s, args.iters, args.seed, args.stragglers)
    # identity 分配下 worker w 负责分区 w。异构压力测试里，
    # 让关键分区恰好是 'ignore' 基线会系统性丢掉的那个。
    critical = min(schedule[0]) if schedule else 0

    X, y, partition_indices = make_dataset(
        n, args.d, args.p, args.seed, args.data, critical)
    if args.data == "hetero":
        if args.stragglers == "fixed":
            detail = "'ignore' never sees it (its owner always straggles)."
        else:
            detail = "'ignore' drops it whenever its owner straggles."
        print(f"[data] heterogeneous: partition {critical} has its own "
              f"label rule; {detail}")

    print(f"[setup] n={n}, s={s}, d={args.d}, p={args.p}, "
          f"iters={args.iters}, lr={args.lr}, data={args.data}, "
          f"stragglers={args.stragglers}")
    print(f"[setup] schedule round 0: stragglers={sorted(schedule[0])}")

    results = []
    for scheme in schemes:
        print(f"\n--- {scheme} ---")
        results.append(run_scheme(scheme, args,
                                  (X, y, partition_indices), schedule))

    print_summary(results)
    try:
        plot_results(results, args, args.save)
        print(f"\n[plot] saved to {args.save}")
    except Exception as exc:       # 绘图失败不能影响实验结果
        print(f"\n[plot] skipped ({exc})")


if __name__ == "__main__":
    main()
