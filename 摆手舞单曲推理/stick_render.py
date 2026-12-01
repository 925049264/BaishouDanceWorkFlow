#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""火柴人渲染器（独立进程，供 predict.py 调用）

为什么是独立进程：librosa 的 numba JIT 与 matplotlib 在同一进程里会直接段错误，
而特征提取又必须用 librosa。因此渲染这一步刻意只依赖 numpy + matplotlib + ffmpeg，
不 import librosa / numba / torch。

用法
    python3 stick_render.py job.npz

job.npz 字段
    kps    float32 [T,25,3]   整段时间轴上的关键点，前奏/结尾用 NaN 占位
    lims   float64 [2,2]      固定镜头范围 [(xmin,ymin),(xmax,ymax)]
    texts  str(json)          每帧两行文字 [["标题行","副标题行"], ...]
    title  str                左上角曲名
    fps    int                帧率
    audio  str                原音频路径（直接 mux 进 mp4）
    out    str                输出 mp4 路径
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

# MediaPipe/AIST 25 关节骨架连接（与数据集一致）
BONES = [(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (8, 1),
         (8, 9), (9, 10), (10, 11), (11, 22), (11, 24), (8, 12), (12, 13), (13, 14),
         (14, 19), (14, 21), (0, 15), (0, 16), (15, 17), (16, 18)]


def _project(kps, az=20.0, el=10.0):
    """根关节(8=骨盆)居中 -> 固定斜视角旋转 -> 取 xy。"""
    P = np.asarray(kps, np.float64).copy()
    root = P[:, 8, :].copy()
    P = P - root[:, None, :]
    a, e = np.deg2rad(az), np.deg2rad(el)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    Q = P @ (Rz @ Rx).T
    xy = Q[..., :2].copy()
    xy[..., 1] *= -1.0
    return xy, Q[..., 2]


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP",
                                       "Noto Sans CJK TC", "Droid Sans Fallback", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def render(kps, out_path, texts=None, title="", fps=30, lims=None, dpi=80, figsize=(6.0, 6.0)):
    plt = _setup_mpl()
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection

    xy, _ = _project(kps)
    if lims is None:
        ok = np.isfinite(xy).all(-1).all(-1)
        vals = xy[ok].reshape(-1, 2) if ok.any() else np.zeros((1, 2))
        lo, hi = np.percentile(vals, 0.5, axis=0), np.percentile(vals, 99.5, axis=0)
    else:
        lo, hi = np.asarray(lims[0], float), np.asarray(lims[1], float)
    pad = 0.12 * np.maximum(hi - lo, 1e-3)
    lo, hi = lo - pad, hi + pad

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal"); ax.axis("off")
    fig.patch.set_facecolor("#0f1318"); ax.set_facecolor("#0f1318")
    lc = LineCollection([], linewidths=3.2, colors="#54c8ff")
    ax.add_collection(lc)
    sc = ax.scatter(xy[0, :, 0], xy[0, :, 1], s=16, c="#ffd166", zorder=3)
    ax.text(0.03, 0.97, title, transform=ax.transAxes, color="w", fontsize=13, va="top")
    t2 = ax.text(0.03, 0.91, "", transform=ax.transAxes, color="#7ee2a8", fontsize=12, va="top")
    t3 = ax.text(0.03, 0.86, "", transform=ax.transAxes, color="#9aa7b4", fontsize=10, va="top")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    w = FFMpegWriter(fps=fps, codec="libx264",
                     extra_args=["-pix_fmt", "yuv420p", "-crf", "24"])
    with w.saving(fig, out_path, dpi=dpi) as writer:
        for i in range(len(xy)):
            lc.set_segments([[xy[i, a], xy[i, b]] for a, b in BONES])
            sc.set_offsets(xy[i])
            if texts is not None:
                t2.set_text(texts[i][0])
                t3.set_text(texts[i][1] if len(texts[i]) > 1 else "")
            writer.grab_frame()
            if i % 500 == 0:
                print("    frame %d/%d" % (i, len(xy)), flush=True)
    plt.close(fig)


def mux(video_path, audio_path, out_path):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-i", audio_path,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", out_path], check=True)


def main():
    job = np.load(sys.argv[1], allow_pickle=True)
    kps = job["kps"]
    lims = job["lims"] if "lims" in job else None
    texts = json.loads(str(job["texts"])) if "texts" in job else None
    title = str(job["title"]) if "title" in job else ""
    fps = int(job["fps"]) if "fps" in job else 30
    audio = str(job["audio"]) if "audio" in job else ""
    out = str(job["out"])

    raw = os.path.join(tempfile.gettempdir(), "stick_raw_%d.mp4" % os.getpid())
    print("  渲染 %d 帧 (%dx%d 骨架)…" % (len(kps), kps.shape[1], kps.shape[2]), flush=True)
    render(kps, raw, texts=texts, title=title, fps=fps, lims=lims)
    if audio and os.path.exists(audio):
        mux(raw, audio, out)
        os.remove(raw)
    else:
        os.replace(raw, out)
    print("  ->", out, flush=True)


if __name__ == "__main__":
    main()
