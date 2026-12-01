#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""土家摆手舞 单曲推理：音频 → 起舞位置 + 编舞表 → 带音乐的火柴人视频

本文件夹是自包含的，不依赖项目里的任何其它路径：
  choreo_analyzer.py             节拍网格 + 强拍相位 + 规则起舞点（与训练同一份代码）
  build_dataset.py               59 维特征 / 动作重定时 / 投影（只用到其中几个纯函数）
  models.py                      两个模型的结构定义
  ckpt/deploy_start.pt           起舞起点检测（StartConv）
  ckpt/deploy_bar.pt             逐八拍编舞（BarTransformer）
  数据集_摆手舞/motion/lib/*.npz  九段归一化动作库（含 keypoints3d）
  stick_render.py                火柴人渲染器（子进程调用）

用法
    python3 predict.py                           # 用 music/ 目录下唯一的音频
    python3 predict.py music/song.mp3            # 指定文件
    python3 predict.py --dir 别的目录            # 指定目录（其中只能有一个音频）
    python3 predict.py --use-rule-onset          # 起舞点用规则算，不用模型
    python3 predict.py --no-video                # 只出编舞表，不渲染

产出（默认写到 output/）
    <曲名>_编舞表.csv     逐段编舞表
    <曲名>_预测信息.json  起舞点、BPM、逐八拍标签、各段置信度
    <曲名>_火柴人.mp4     与歌曲等长的火柴人视频（含原声）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import choreo_analyzer as ca          # noqa: E402
import build_dataset as bd            # noqa: E402

AUDIO_EXT = (".mp3", ".ogg", ".wav", ".flac", ".m4a", ".aac", ".wma")
SR = 22050
FPS = 30          # 动作帧率
FPB = 210         # 每个八拍 210 帧
NF = 32           # 每八拍池化成 32 帧喂给主模型（与训练一致）
MODELS = os.path.join(BASE, "ckpt")
MUSIC_DIR = os.path.join(BASE, "music")
OUT_DIR = os.path.join(BASE, "output")


# ----------------------------------------------------------------- 基础工具
def log(msg=""):
    print(msg, flush=True)


def find_audio(arg_dir=None):
    """定位唯一音频文件。"""
    d = arg_dir or os.getcwd()
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(AUDIO_EXT))
    if len(files) == 1:
        return os.path.join(d, files[0])
    if not files:
        raise SystemExit("目录 %s 里没有找到音频文件（支持 %s）" % (d, ", ".join(AUDIO_EXT)))
    raise SystemExit("目录 %s 里有 %d 个音频文件，请用参数指定其中一个：\n  %s"
                     % (d, len(files), "\n  ".join(files)))


def decode_audio(path):
    """统一解码成 22050Hz 单声道；librosa 失败则退回 ffmpeg。"""
    try:
        y, sr = ca.load_audio(path)
        return np.asarray(y, np.float32), int(sr)
    except Exception as e:
        log("  librosa 解码失败(%s)，改用 ffmpeg …" % e)
        tmp = os.path.join(tempfile.gettempdir(), "dsh_pred_%d.wav" % os.getpid())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path,
                        "-ac", "1", "-ar", str(SR), tmp], check=True)
        import soundfile as sf
        y, sr = sf.read(tmp, dtype="float32")
        os.remove(tmp)
        return np.asarray(y, np.float32), int(sr)


# ----------------------------------------------------------------- 模型
def _load_ckpt(path, device):
    """兼容不同 torch 版本：weights_only 参数在 torch < 2.0 上不存在。"""
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_models(device="cpu"):
    import torch
    ps = os.path.join(MODELS, "deploy_start.pt")
    pb = os.path.join(MODELS, "deploy_bar.pt")
    for p in (ps, pb):
        if not os.path.exists(p):
            raise SystemExit("缺少模型文件 %s（这个文件夹不完整，请重新拷贝整个 摆手舞单曲推理 目录）" % p)
    a = _load_ckpt(ps, device)
    b = _load_ckpt(pb, device)
    from models import StartConv, BarTransformer
    m_start = StartConv(C=59).to(device)
    m_start.load_state_dict(a["state"])
    m_start.eval()
    m_bar = BarTransformer().to(device)
    m_bar.load_state_dict(b["state"])
    m_bar.eval()
    return dict(start=m_start, bar=m_bar,
                mu_s=np.asarray(a["mu"], np.float32), sd_s=np.asarray(a["sd"], np.float32),
                mu_b=np.asarray(b["mu"], np.float32), sd_b=np.asarray(b["sd"], np.float32),
                vocab=list(b["vocab"]))


def predict_onset(mp, feats, times, bar_len, device="cpu"):
    """逐帧概率 → 起舞时刻（与 exp/data.py 的 decode_start 同一套解码）。"""
    import torch
    arr = ((feats - mp["mu_s"]) / mp["sd_s"]).astype(np.float32)
    X = torch.from_numpy(arr)[None].to(device)
    with torch.no_grad():
        p = torch.sigmoid(mp["start"](X))[0].cpu().numpy()
    W = max(4, int(bar_len * ca.SR / ca.HOP))          # 一个八拍对应的特征帧数
    sm = np.convolve(p, np.ones(W) / W, mode="same")
    need = max(1, W)
    t_on = None
    for i in range(len(sm)):
        j = min(len(sm), i + need)
        if sm[i] > 0.5 and sm[i:j].min() > 0.375:
            t_on = float(times[i])
            break
    if t_on is None:
        idx = int(np.argmax(sm > 0.5)) if (sm > 0.5).any() else len(sm) - 1
        t_on = float(times[idx])
    return t_on, p, sm


def predict_tokens(mp, feats, times, beats, start_idx, n_bars, device="cpu"):
    """逐八拍标签 + 每段置信度。"""
    import torch
    mu, sd = mp["mu_b"], mp["sd_b"]
    bars, conf = [], []
    for k in range(n_bars):
        i0 = start_idx + k * 8
        i1 = start_idx + (k + 1) * 8
        t0 = beats[i0]
        t1 = beats[i1] if i1 < len(beats) else beats[-1] + float(np.median(np.diff(beats)))
        f0 = int(np.searchsorted(times, t0, "left"))
        f1 = int(np.searchsorted(times, t1, "left"))
        f1 = max(f1, f0 + 1)
        f0 = min(f0, len(feats) - 1)
        f1 = min(f1, len(feats))
        seg = ((feats[f0:f1] - mu) / sd).astype(np.float32)
        idx = np.linspace(0, len(seg) - 1, NF)
        x = np.arange(len(seg))
        w = np.stack([np.interp(idx, x, seg[:, c]) for c in range(seg.shape[1])], 1)
        bars.append(w.astype(np.float32))   # np.interp 返回 float64，必须转回 float32
    if not bars:
        return [], []
    X = torch.from_numpy(np.stack(bars))[None].to(device)
    M = torch.ones(1, len(bars), dtype=torch.bool, device=device)
    with torch.no_grad():
        prob = torch.softmax(mp["bar"](X, M), dim=-1)[0].cpu().numpy()
    lab = prob.argmax(-1)
    return lab.tolist(), prob.max(-1).tolist()


def tokens_to_segments(tokens, beats, start_idx, vocab):
    """把逐八拍标签压成段表（连续同标签合并）。"""
    segs, i = [], 0
    while i < len(tokens):
        j = i
        while j + 1 < len(tokens) and tokens[j + 1] == tokens[i]:
            j += 1
        i0, i1 = start_idx + i * 8, start_idx + (j + 1) * 8
        t0 = float(beats[i0])
        t1 = float(beats[i1]) if i1 < len(beats) else float(beats[-1])
        segs.append(dict(action=vocab[tokens[i]], bars=j - i + 1,
                         bar_from=i + 1, bar_to=j + 1, start_bar=i, end_bar=j + 1,
                         t0=t0, t1=t1))
        i = j + 1
    return segs


# ----------------------------------------------------------------- 动作拼装
def assemble_motion(segs, orient_fix=True):
    """段表 → (poses[T,72], trans[T,3], keypoints3d[T,25,3], 段帧号)。

    与 build_dataset._song_worker 的装配完全一致：四元数 slerp 重定时、根朝向对齐、
    Th 相对化后逐段重锚定。额外的 orient_fix 会把同一个 q_corr 也作用到 keypoints3d 上，
    避免火柴人在段切换处突然转身（build_dataset.step_video 没有做这一步）。
    """
    from scipy.spatial.transform import Rotation
    lib = bd.load_lib()
    P_all, T_all, K_all, meta = [], [], [], []
    anchor = np.zeros(3, np.float64)
    prev_q_end, prev_R = None, None
    cursor = 0
    for s in segs:
        a = s["action"]
        if a not in lib:
            raise SystemExit("动作库里没有 %s" % a)
        n_out = max(1, int(round((s["t1"] - s["t0"]) * FPS)))
        P = bd.resample_aa(lib[a]["poses"], n_out).astype(np.float64)
        Tr = bd.resample_lin(lib[a]["trans"], n_out).astype(np.float64)
        Kraw = lib[a]["keypoints3d"].reshape(len(lib[a]["keypoints3d"]), -1)
        K = bd.resample_lin(Kraw, n_out).reshape(n_out, 25, 3).astype(np.float64)

        q_root = Rotation.from_rotvec(P[:, :3])
        R_now = None
        if prev_q_end is not None:
            q_corr = Rotation.from_quat(prev_q_end) * Rotation.from_rotvec(P[0, :3]).inv()
            R_now = q_corr.as_matrix()
            Tr = (Tr - Tr[0]) @ R_now.T + Tr[0]
            q_root = q_corr * q_root
            if orient_fix and prev_R is not None:
                # 把上一段已用过的对齐旋转也补到 keypoints 上（刚性旋转，绕骨盆）
                K = (K - K[:, 8:9, :]) @ prev_R.T + K[:, 8:9, :]
        P[:, :3] = q_root.as_rotvec()
        Tr = Tr - Tr[0] + anchor
        anchor = Tr[-1].copy()
        prev_q_end = q_root[-1].as_quat().ravel()
        prev_R = R_now
        K = K - K[0, 8, :] + Tr[0]

        P_all.append(P); T_all.append(Tr); K_all.append(K)
        meta.append(dict(action=a, bars=s["bars"], t0=s["t0"], t1=s["t1"],
                         f0=cursor, f1=cursor + n_out))
        cursor += n_out

    return (np.concatenate(P_all, 0).astype(np.float32),
            np.concatenate(T_all, 0).astype(np.float32),
            np.concatenate(K_all, 0).astype(np.float32),
            meta)


# ----------------------------------------------------------------- 视频
def mux_with_file(video_path, audio_path, out_path):
    """把原始音频文件直接合进视频（视频流 copy，不重编码）。"""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-i", audio_path,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", out_path], check=True)


def write_video(kps_dance, meta, duration, onset_s, stem, audio_path, out_path):
    plt_free = None
    total_n = int(round(duration * FPS))
    intro_n = int(round(onset_s * FPS))
    end_n = min(total_n, intro_n + len(kps_dance))
    K_full = np.full((total_n, 25, 3), np.nan, np.float32)
    K_full[intro_n:end_n] = kps_dance[:end_n - intro_n]

    texts = []
    for i in range(total_n):
        t = i / FPS
        if i < intro_n:
            texts.append(("前奏(未起舞)", "t = %.2f / %.2f s" % (t, duration)))
        elif i >= end_n:
            texts.append(("舞蹈结束", "t = %.2f / %.2f s" % (t, duration)))
        else:
            texts.append(("", "t = %.2f / %.2f s" % (t, duration)))
    for sg in meta:
        nfr = sg["f1"] - sg["f0"]
        for i in range(nfr):
            gi = intro_n + sg["f0"] + i
            if gi >= end_n:
                break
            bi = min(int(i / max(1e-9, nfr / sg["bars"])) + 1, sg["bars"])
            texts[gi] = ("%s   (%d 个八拍)" % (sg["action"], sg["bars"]),
                         "第 %d/%d 个八拍    t = %.2f / %.2f s" % (bi, sg["bars"], gi / FPS, duration))

    xy2, _ = bd._project(kps_dance)
    vals = xy2[np.isfinite(xy2).all(-1)].reshape(-1, 2)
    lims = np.stack([np.percentile(vals, 0.5, axis=0), np.percentile(vals, 99.5, axis=0)])

    # 渲染放到独立子进程：librosa 的 numba JIT 与 matplotlib 同进程会段错误
    job = os.path.join(tempfile.gettempdir(), "stick_job_%d.npz" % os.getpid())
    np.savez_compressed(job, kps=K_full.astype(np.float32), lims=lims.astype(np.float64),
                        texts=json.dumps(texts, ensure_ascii=False), title=stem,
                        fps=FPS, audio=os.path.abspath(audio_path),
                        out=os.path.abspath(out_path))
    log("  渲染 %d 帧（前奏 %d + 舞蹈 %d + 结尾 %d）…"
        % (total_n, intro_n, end_n - intro_n, total_n - end_n))
    r = subprocess.run([sys.executable, os.path.join(BASE, "stick_render.py"), job])
    os.remove(job)
    if r.returncode != 0:
        raise SystemExit("渲染子进程失败（exit=%d）" % r.returncode)
    return total_n, intro_n, end_n


# ----------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="音频 → 编舞表 + 起舞位置 → 火柴人视频")
    ap.add_argument("audio", nargs="?", default=None,
                    help="音频文件；省略则自动在 music/ 里找唯一音频")
    ap.add_argument("--dir", default=None, help="音频所在目录（省略则用 music/）")
    ap.add_argument("--outdir", default=None, help="输出目录，缺省为 output/")
    ap.add_argument("--use-rule-onset", action="store_true", help="用规则定位起舞点，不用模型")
    ap.add_argument("--no-video", action="store_true", help="只出编舞表，不渲染视频")
    ap.add_argument("--no-orient-fix", action="store_true", help="不做 keypoints 的朝向修正")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    t_start = time.time()
    src_dir = args.dir or (MUSIC_DIR if os.path.isdir(MUSIC_DIR) else os.getcwd())
    path = args.audio or find_audio(src_dir)
    if not os.path.exists(path):
        path = os.path.join(args.dir or os.getcwd(), args.audio)
    if not os.path.exists(path):
        raise SystemExit("找不到音频文件：%s" % path)
    stem = os.path.splitext(os.path.basename(path))[0]
    outdir = args.outdir or OUT_DIR
    os.makedirs(outdir, exist_ok=True)

    log("=" * 68)
    log("音频: %s" % path)

    # ---- 1. 节拍网格（与训练同一份代码）
    log("[1/6] 节拍/强拍相位检测 …")
    info = ca.analyze_audio(path)
    if not info.get("ok"):
        raise SystemExit("节拍检测失败：%s" % info.get("err"))
    beats = np.asarray(info["beat_times"], dtype=np.float64)
    rule_start_idx = int(info["start_idx"])
    rule_onset = float(beats[rule_start_idx])
    bar_len = float(np.median(np.diff(beats))) * 8
    log("      BPM=%.1f  拍数=%d  一个八拍≈%.2f s  规则起舞点=%.2f s"
        % (info["bpm"], len(beats), bar_len, rule_onset))

    # ---- 2. 特征
    log("[2/6] 提取 59 维特征 …")
    y, sr = ca.load_audio(path)
    duration = len(y) / sr
    feats, times, in_dance, n_bars_rule = bd.compute_features(y, sr, info)
    log("      时长 %.2f s，特征 %d 帧 × %d 维" % (duration, len(feats), feats.shape[1]))

    # ---- 3. 起舞位置
    log("[3/6] 起舞位置：模型判定 …")
    mp = load_models(args.device)
    t_model, p_on, sm = predict_onset(mp, feats, times, bar_len, args.device)
    k_model = int(np.argmin(np.abs(beats - t_model)))
    k_model = k_model + ((int(info["downbeat_phase"]) - k_model) % 8)   # 对齐到强拍相位
    k_model = max(0, min(k_model, len(beats) - 1))
    onset_model = float(beats[k_model])
    if args.use_rule_onset:
        start_idx, onset = rule_start_idx, rule_onset
        log("      使用【规则】起舞点 %.2f s（模型给的是 %.2f s）" % (onset, onset_model))
    else:
        start_idx, onset = k_model, onset_model
        log("      使用【模型】起舞点 %.2f s（规则给的是 %.2f s，相差 %.2f s）"
            % (onset, rule_onset, onset_model - rule_onset))

    # ---- 4. 逐八拍编舞
    n_bars = max(0, (len(beats) - start_idx) // 8)
    if n_bars == 0:
        raise SystemExit("起舞点之后不足一个八拍，无法编舞")
    log("[4/6] 逐八拍编舞预测（%d 个八拍）…" % n_bars)
    tokens, conf = predict_tokens(mp, feats, times, beats, start_idx, n_bars, args.device)
    vocab = mp["vocab"]
    segs = tokens_to_segments(tokens, beats, start_idx, vocab)
    log("      得到 %d 段：" % len(segs))
    for s in segs[:10]:
        log("        %-6s %d 个八拍   %.2f–%.2f s" % (s["action"], s["bars"], s["t0"], s["t1"]))
    if len(segs) > 10:
        log("        …（共 %d 段）" % len(segs))
    cnt = {}
    for t in tokens:
        cnt[vocab[t]] = cnt.get(vocab[t], 0) + 1
    log("      动作占比: " + "  ".join("%s %d" % (k, v) for k, v in cnt.items()))

    # ---- 5. 写编舞表
    log("[5/6] 写编舞表 …")
    csv_path = os.path.join(outdir, stem + "_编舞表.csv")
    rows = ["序号,动作名称,八拍数,八拍范围,开始时间(s),结束时间(s),时长(s),置信度"]
    p = 0
    for i, s in enumerate(segs, 1):
        c = float(np.mean(conf[p:p + s["bars"]])) if conf else float("nan")
        p += s["bars"]
        rows.append("%d,%s,%d,%d-%d,%.2f,%.2f,%.2f,%.3f"
                    % (i, s["action"], s["bars"], s["bar_from"], s["bar_to"],
                       s["t0"], s["t1"], s["t1"] - s["t0"], c))
    open(csv_path, "w", encoding="utf-8-sig").write("\n".join(rows) + "\n")
    log("      -> " + csv_path)

    meta_path = os.path.join(outdir, stem + "_预测信息.json")
    json.dump({
        "audio": os.path.abspath(path),
        "duration_s": round(duration, 3),
        "bpm": round(float(info["bpm"]), 2),
        "bar_seconds": round(bar_len, 3),
        "downbeat_phase": int(info["downbeat_phase"]),
        "onset": {"used_s": round(onset, 3), "onset_bar_index": int(start_idx),
                  "model_s": round(onset_model, 3), "rule_s": round(rule_onset, 3)},
        "n_bars": n_bars,
        "tokens": [vocab[t] for t in tokens],
        "token_ids": tokens,
        "segments": [dict(action=s["action"], bars=s["bars"],
                          t0=round(s["t0"], 3), t1=round(s["t1"], 3)) for s in segs],
        "models": {"start": "models/deploy_start.pt", "bar": "models/deploy_bar.pt"},
    }, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("      -> " + meta_path)

    # ---- 6. 视频
    if args.no_video:
        log("[6/6] 跳过视频渲染（--no-video）")
    else:
        log("[6/6] 拼装动作并渲染火柴人视频 …")
        poses, trans, kps, meta = assemble_motion(segs, orient_fix=not args.no_orient_fix)
        log("      动作 %d 帧（%.1f s @%d fps）" % (len(poses), len(poses) / FPS, FPS))
        mp4 = os.path.join(outdir, stem + "_火柴人.mp4")
        write_video(kps, meta, duration, onset, stem, path, mp4)
        log("      -> " + mp4)

    log("=" * 68)
    log("完成，用时 %.1f s" % (time.time() - t_start))
    log("起舞位置：%.2f s（第 %d 个八拍，BPM %.1f）" % (onset, start_idx, info["bpm"]))
    log("编舞表：%d 段 / %d 个八拍" % (len(segs), n_bars))


if __name__ == "__main__":
    main()
