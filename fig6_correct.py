"""Fig. 6 星座图二分类 | 修正版，逐帧归一化

运行 python fig6_correct.py --plot
只看低信噪比可用 python fig6_correct.py --snr -8 --plot
默认用 NumPy 计算并保存 CSV，绘图另需 Matplotlib。输出在脚本所在目录。
这是 AWGN 下的归一化对照实验，采用 RGB 密度图和最近均值分类器。
原论文没有给出的每帧点数、窗口大小、分档阈值等在这里采用演示值。
"""
import argparse
import csv
from pathlib import Path

import numpy as np


def prepare_for_image(y):
    """输入为复数矩阵，每行一帧。此函数是两版的唯一区别。"""
    # 每帧使用自身的接收均方根幅度，不需要调制类别或测试集统计量。
    rms = np.sqrt(np.mean(np.abs(y)**2, axis=1, keepdims=True))
    return y / np.maximum(rms, 1e-12)


SIDE = 128
LIMIT = 5.0
N_TRAIN, N_TEST = 2100, 900  # 每个 SNR 下每个类别的帧数
BATCH = 100
ORDERS = (16, 64)
RGB = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 0]])
FIELDS = ["snr_db", "symbols", "seed", "test_n", "raw_power16", "raw_power64",
          "input_power16", "input_power64", "input_gap_db",
          "errors16", "errors64", "accuracy_pct"]


def generate(rng, m, db, count, symbols):
    """独立等概率 QAM 符号，加噪方差由每帧实测功率和指定 SNR 决定。"""
    k = int(np.sqrt(m))
    iq = rng.integers(k, size=(count, symbols, 2), dtype=np.int32)
    iq = (2 * iq - (k - 1)).astype(float)
    power = np.einsum("bni,bni->b", iq, iq) / symbols
    inv_snr = 10.0 ** (-db / 10)
    noise = rng.standard_normal(iq.shape) * np.sqrt(power * inv_snr / 2)[:, None, None]
    rx = iq + noise
    y = rx[:, :, 0] + 1j * rx[:, :, 1]

    # 统一画布单位，沿用上次实验的坐标范围。同一 SNR 下所有类别、帧共用一把尺。
    # 这里的公共常数只改变坐标单位，保持所有帧之间的功率比。
    unit = np.sqrt(10.0) * np.sqrt(1.0 + inv_snr)
    z = prepare_for_image(y / unit)
    return y, z


def density(z):
    """在固定画布上统计 3×3 窗口的点数，窗口步长为 1 像素。"""
    count = len(z)
    i = np.floor((z.real + LIMIT) * (SIDE / (2 * LIMIT))).astype(np.int32)
    q = np.floor((z.imag + LIMIT) * (SIDE / (2 * LIMIT))).astype(np.int32)
    inside = (i >= 0) & (i < SIDE) & (q >= 0) & (q < SIDE)
    pos = np.arange(count)[:, None] * SIDE**2 + (SIDE - 1 - q) * SIDE + i
    hist = np.bincount(pos[inside], minlength=count * SIDE**2)
    a = hist.reshape(count, SIDE, SIDE).astype(np.int32)
    b = a.copy()
    b[:, 1:] += a[:, :-1]
    b[:, :-1] += a[:, 1:]
    a[:] = b
    a[:, :, 1:] += b[:, :, :-1]
    a[:, :, :-1] += b[:, :, 1:]
    # 0 背景，1 到 2 个点为蓝色，3 到 5 个点为绿色，至少 6 个点为黄色。
    return (a > 0).astype(np.uint8) + (a >= 3) + (a >= 6)


def run(db, symbols, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, db + 8]))
    centers = np.zeros((2, SIDE, SIDE, 3))
    for c, m in enumerate(ORDERS):
        for start in range(0, N_TRAIN, BATCH):
            _, z = generate(rng, m, db, min(BATCH, N_TRAIN - start), symbols)
            d = density(z)
            centers[c, :, :, 0] += (d == 3).sum(axis=0)
            centers[c, :, :, 1] += (d >= 2).sum(axis=0)
            centers[c, :, :, 2] += (d == 1).sum(axis=0)
    centers /= N_TRAIN

    # 比较 RGB 图到两个类别模板的欧氏距离。查表仅为加速内积计算。
    diff = centers[1] - centers[0]
    lookup = (diff @ RGB.T).reshape(-1, 4)
    cutoff = ((centers[1] + centers[0]) * diff).sum() / 2
    pixels = np.arange(SIDE**2)
    errors = np.zeros(2, dtype=int)
    raw_power = np.zeros(2)
    input_power = np.zeros(2)
    examples = []
    # 延续随机数流生成新的测试样本。测试功率仅作诊断，不参与分类。
    for c, m in enumerate(ORDERS):
        for start in range(0, N_TEST, BATCH):
            y, z = generate(rng, m, db, min(BATCH, N_TEST - start), symbols)
            raw_power[c] += np.mean(np.abs(y)**2, axis=1).sum()
            input_power[c] += np.mean(np.abs(z)**2, axis=1).sum()
            d = density(z)
            if start == 0:
                examples.append(d[0].copy())
            scores = lookup[pixels, d.reshape(len(d), -1)].sum(axis=1)
            errors[c] += np.count_nonzero((scores > cutoff) != c)
    raw_power /= N_TEST
    input_power /= N_TEST
    gap = 10 * np.log10(input_power[1] / input_power[0])
    accuracy = 100 * (1 - errors.sum() / (2 * N_TEST))
    row = [db, symbols, seed, 2 * N_TEST, *raw_power.round(6), *input_power.round(6),
           round(gap, 5), *errors, round(accuracy, 4)]
    return row, examples


def save_plot(rows, samples, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    snrs = [r[0] for r in rows]
    cmap = ListedColormap(["#0a1424", "#2778e8", "#29d18b", "#ffd941"])
    n = len(samples)
    fig = plt.figure(figsize=(10, 2.45 * n + 0.8), layout="constrained")
    grid = fig.add_gridspec(n, 3, width_ratios=[1, 1, 2])
    for i, (db, images) in enumerate(samples.items()):
        for j, d in enumerate(images):
            ax = fig.add_subplot(grid[i, j])
            ax.imshow(d, cmap=cmap, vmin=0, vmax=3, interpolation="nearest",
                      extent=(-LIMIT, LIMIT, -LIMIT, LIMIT))
            ax.set_title(f"{ORDERS[j]}QAM, {db} dB")
            ax.set_xticks([])
            ax.set_yticks([])
    ax = fig.add_subplot(grid[:, 2])
    ax.plot(snrs, [r[-1] for r in rows], "o-", color="#126a82")
    ax.set(xlabel="SNR (dB)", ylabel="Test accuracy (%)", ylim=(40, 104))
    ax.set_xticks(snrs)
    ax.grid(alpha=0.25)
    fig.suptitle(path.stem)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--symbols", type=int, default=1024)
    parser.add_argument("--snr", nargs="+", type=int, choices=range(-8, 19, 2),
                        default=list(range(-8, 19, 2)))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or args.symbols < 1:
        parser.error("Use a nonnegative seed and a positive symbol count.")
    snrs = sorted(set(args.snr))
    target = Path(__file__).resolve().with_suffix(".csv")
    rows, samples = [], {}
    print("SNR (dB)    Input power gap (dB)    Accuracy (%)")
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for db in snrs:
            row, examples = run(db, args.symbols, args.seed)
            rows.append(row)
            writer.writerow(row)
            if db in (snrs[0], snrs[-1]):
                samples[db] = examples
            print(f"{db:8d}    {row[8]:20.4f}    {row[-1]:12.4f}", flush=True)
    print(target)
    if args.plot:
        save_plot(rows, samples, target.with_suffix(".png"))


if __name__ == "__main__":
    main()
