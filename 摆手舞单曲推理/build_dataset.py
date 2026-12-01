#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
摆手舞 数据集构建:  音频(22050Hz) + 编舞标签序列 + SMPL 动作库/整曲拼接 + 校验视频

数据来源
  - 音频:      当前目录 *.ogg  (统一重采样 22050Hz 单声道)
  - 标签:      编舞表_情绪版/ (主)  编舞表/ (对照)
  - 动作库:    当前目录 9 个 EasyMoCap 目录 -> smpl/*.json  (Rh(3)+poses(69)=72 轴角, Th 平移)
                  归一化: 每八拍固定 FPB=210 帧 @30fps (7.00s, 实测 9 段中位数)

用法
  python3 build_dataset.py --steps motion song tensors meta stats
  python3 build_dataset.py --steps video
"""
from __future__ import annotations
import argparse, json, os, sys, glob, time
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import choreo_analyzer as ca

SR, HOP = 22050, 512           # 与 DanceMVP 一致
FPS_MOT, FPB = 30, 210         # 动作 fps / 每八拍帧数(=7.00s)
OUT = os.path.join(BASE, "数据集_摆手舞")
CHOREO_EMO, CHOREO_TRAD = os.path.join(BASE, "编舞表_情绪版"), os.path.join(BASE, "编舞表")

VOCAB = ["双摆", "播种", "擦背", "推磨", "丰收", "比脚", "磨鹰", "单摆", "变换动作"]
BARS = {"双摆": 4, "播种": 2, "擦背": 4, "推磨": 2, "丰收": 4, "比脚": 4, "磨鹰": 2, "单摆": 1, "变换动作": 1}
WORD2LABEL = {"Double-swing": "双摆", "Sowing": "播种", "Back-rubbing": "擦背", "Mill-pushing": "推磨",
              "Harvest": "丰收", "Foot-comparing": "比脚", "Eagle-mimicking": "磨鹰",
              "Single-swing": "单摆", "Connecting": "变换动作"}
BONES = [(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (8, 1),
         (8, 9), (9, 10), (10, 11), (11, 22), (11, 24), (8, 12), (12, 13), (13, 14),
         (14, 19), (14, 21), (0, 15), (0, 16), (15, 17), (16, 18)]
AUDIO_EXT = (".ogg", ".mp3", ".wav", ".flac")


def log(*a):
    print(*a, flush=True)


def mkdirs():
    for d in ["audio_22k", "feats", "labels", "motion", "motion/lib", "motion/song",
              "tensor", "tensor/seq", "tensor/win1", "tensor/win3", "meta", "videos"]:
        os.makedirs(os.path.join(OUT, d), exist_ok=True)


# --------------------------------------------------------------- 四元数工具
def aa2q(aa):
    """(..., 3J) 轴角 -> (..., J, 4) 四元数"""
    aa = np.asarray(aa, np.float64)
    lead, J = aa.shape[:-1], aa.shape[-1] // 3
    return Rotation.from_rotvec(aa.reshape(-1, 3)).as_quat().reshape(lead + (J, 4))


def q2aa(q):
    """(..., J, 4) 四元数 -> (..., 3J) 轴角"""
    q = np.asarray(q, np.float64)
    lead, J = q.shape[:-2], q.shape[-2]
    return Rotation.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(lead + (J * 3,))


def slerp_track(q, t):
    """q: (T,J,4) 单位四元数; t: (N,) 小数帧索引 -> (N,J,4)"""
    T = q.shape[0]
    i0 = np.clip(np.floor(t).astype(int), 0, T - 1)
    i1 = np.clip(i0 + 1, 0, T - 1)
    f = (t - i0)[:, None, None]
    q0, q1 = q[i0], q[i1]
    d = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.clip(np.abs(d), -1.0, 1.0)
    th = np.arccos(d)
    s = np.sin(th)
    small = s < 1e-6
    s_safe = np.where(small, 1.0, s)
    w0 = np.where(small, 1.0 - f, np.sin((1.0 - f) * th) / s_safe)
    w1 = np.where(small, f, np.sin(f * th) / s_safe)
    out = w0 * q0 + w1 * q1
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.where(n < 1e-8, q0, out / np.maximum(n, 1e-12))


def resample_aa(aa, T_out):
    aa = np.asarray(aa, np.float32)
    T = aa.shape[0]
    if T == T_out:
        return aa.copy()
    t = np.linspace(0.0, T - 1.0, T_out)
    return q2aa(slerp_track(aa2q(aa), t)).astype(np.float32)


def resample_lin(x, T_out):
    x = np.asarray(x, np.float32)
    T = x.shape[0]
    if T == T_out:
        return x.copy()
    t = np.linspace(0.0, T - 1.0, T_out)
    idx = np.arange(T, dtype=np.float64)
    flat = x.reshape(T, -1)
    out = np.stack([np.interp(t, idx, flat[:, c]) for c in range(flat.shape[1])], axis=1)
    return out.reshape((T_out,) + x.shape[1:]).astype(np.float32)


# --------------------------------------------------------------- 动作库
def load_clip(folder):
    fs = sorted(glob.glob(os.path.join(folder, "smpl", "*.json")))
    fs3 = sorted(glob.glob(os.path.join(folder, "keypoints3d", "*.json")))
    T = len(fs)
    poses = np.zeros((T, 72), np.float32)
    trans = np.zeros((T, 3), np.float32)
    shapes = np.zeros((T, 10), np.float32)
    for i, fp in enumerate(fs):
        e = json.load(open(fp))[0]
        poses[i, :3] = np.asarray(e["Rh"], np.float32).ravel()
        poses[i, 3:] = np.asarray(e["poses"], np.float32).ravel()
        trans[i] = np.asarray(e["Th"], np.float32).ravel()
        shapes[i] = np.asarray(e["shapes"], np.float32).ravel()
    kps = np.zeros((len(fs3), 25, 3), np.float32)
    for i, fp in enumerate(fs3):
        kps[i] = np.asarray(json.load(open(fp))[0]["keypoints3d"], np.float32).reshape(25, 3)
    n = min(len(poses), len(kps))
    return poses[:n], trans[:n], shapes[:n], kps[:n]


def action_folders():
    out = []
    for name in sorted(os.listdir(BASE)):
        fp = os.path.join(BASE, name)
        if not (os.path.isdir(fp) and os.path.isdir(os.path.join(fp, "smpl"))):
            continue
        label = next((v for k, v in WORD2LABEL.items() if k in name), None)
        if label:
            out.append((label, fp))
    return out


def step_motion():
    rows = []
    for label, fp in action_folders():
        poses, trans, shapes, kps = load_clip(fp)
        T_out = BARS[label] * FPB
        P = resample_aa(poses, T_out)
        Tr = resample_lin(trans, T_out)
        K = resample_lin(kps.reshape(len(kps), -1), T_out).reshape(T_out, 25, 3)
        betas = np.median(shapes, axis=0).astype(np.float32)
        np.savez_compressed(os.path.join(OUT, "motion", "lib", label + ".npz"),
                            poses=P, trans=Tr, keypoints3d=K, betas=betas,
                            fps=np.int32(FPS_MOT), bars=np.int32(BARS[label]), fpb=np.int32(FPB),
                            src_frames=np.int32(len(poses)), label=label, folder=os.path.basename(fp))
        sec = len(poses) / FPS_MOT / BARS[label]
        rows.append({"动作": label, "目录": os.path.basename(fp), "八拍数": BARS[label],
                     "原始帧数": len(poses), "原始秒每八拍": round(sec, 2),
                     "目标帧数": T_out, "目标秒每八拍": round(T_out / FPS_MOT / max(1, BARS[label]), 2),
                     "时间缩放": round(T_out / max(1, len(poses)), 3)})
        log("  %s %4d -> %4d 帧 (缩放 x%.3f)" % (label, len(poses), T_out, T_out / len(poses)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "motion", "_lib_index.csv"), index=False, encoding="utf-8-sig")


def load_lib():
    lib = {}
    for label in VOCAB:
        z = np.load(os.path.join(OUT, "motion", "lib", label + ".npz"), allow_pickle=True)
        lib[label] = {k: z[k] for k in ["poses", "trans", "keypoints3d"]}
    return lib


# --------------------------------------------------------------- 特征
def compute_features(y, sr, info):
    import librosa
    beats = np.asarray(info["beat_times"])
    start, ibi, bpm = int(info["start_idx"]), float(info["ibi"]), float(info["bpm"])
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=HOP)
    dmfcc = librosa.feature.delta(mfcc, width=9, mode="nearest")
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    try:
        tg = librosa.feature.tempogram(onset_envelope=oenv, sr=sr, hop_length=HOP)
    except Exception:
        tg = librosa.feature.rhythm.tempogram(onset_envelope=oenv, sr=sr, hop_length=HOP)
    tempi = np.asarray(librosa.tempo_frequencies(tg.shape[0], hop_length=HOP, sr=sr), np.float64)
    good = np.isfinite(tempi) & (tempi > 0)          # 第 0 个 lag 对应 inf, 必须清理
    if good.any():
        tempi[~good] = tempi[good].min()
    else:
        tempi[:] = 1.0
    n = min(mfcc.shape[1], chroma.shape[1], len(oenv), len(rms), tg.shape[1])
    mfcc, dmfcc, chroma = mfcc[:, :n], dmfcc[:, :n], chroma[:, :n]
    oenv, rms, tg = oenv[:n], rms[:n], tg[:, :n]
    peak_bin = np.argmax(tg, axis=0)
    peak_val = tg.max(axis=0)
    peak_bpm = tempi[peak_bin]
    bpm_bin = int(np.argmin(np.abs(tempi - bpm)))
    val_at_bpm = tg[bpm_bin]

    times = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=HOP)
    upper = np.clip(np.searchsorted(beats, times, side="left"), 1, len(beats) - 1)
    lower = upper - 1
    span = np.maximum(beats[upper] - beats[lower], 1e-6)
    phase = np.clip((times - beats[lower]) / span, 0.0, 1.0)

    bar_eng = np.zeros(n, np.float32)
    in_dance = np.zeros(n, np.float32)
    n_bars = max(0, (len(beats) - start) // 8)
    for k in range(n_bars):
        b0 = beats[start + k * 8]
        b1 = beats[start + (k + 1) * 8] if start + (k + 1) * 8 < len(beats) else beats[-1] + ibi
        sel = (times >= b0) & (times < b1)
        bar_eng[sel] = float(np.mean(rms[sel])) if sel.any() else 0.0
        in_dance[sel] = 1.0
    bar_eng = bar_eng / (bar_eng.max() + 1e-9)
    rms_n = rms / (np.percentile(rms, 95) + 1e-9)

    feats = np.concatenate([mfcc, dmfcc, chroma,
                            np.stack([peak_bpm / 300.0, peak_val, val_at_bpm]),
                            oenv[None, :], rms_n[None, :], bar_eng[None, :], phase[None, :]],
                           axis=0).T.astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats, times, in_dance, int(n_bars)


# --------------------------------------------------------------- 标签
def read_choreo(csv_path, beats):
    df = pd.read_csv(csv_path)
    segs = []
    for _, r in df.iterrows():
        sb = int(r["起始拍"]) - 1
        bars = int(r["八拍数"])
        t0 = float(beats[sb])
        t1 = float(beats[sb + bars * 8]) if sb + bars * 8 < len(beats) else float(beats[-1] + 0.5)
        assert abs(t0 - float(r["开始时间(s)"])) < 0.05, "起点错位 %s vs %s" % (t0, r["开始时间(s)"])
        segs.append({"action": r["动作名称"], "kind": r["动作类型"], "bars": bars,
                     "t0": round(t0, 4), "t1": round(t1, 4),
                     "bar_range": r["八拍范围"], "intensity": int(r["动作强度(1-4)"]),
                     "energy": int(r["音乐能量(1-3)"]), "amp": int(r["建议幅度(1-4)"]),
                     "cycle": int(r["循环轮次"]), "note": str(r["备注"]) if pd.notna(r["备注"]) else ""})
    return segs


def segs_to_tokens(segs, n_bars):
    tok = []
    for s in segs:
        tok += [s["action"]] * s["bars"]
    return tok[:n_bars]


def song_list():
    return sorted(os.path.splitext(f)[0] for f in os.listdir(BASE) if f.lower().endswith(AUDIO_EXT))


def song_path(name):
    for f in os.listdir(BASE):
        if os.path.splitext(f)[0] == name and f.lower().endswith(AUDIO_EXT):
            return os.path.join(BASE, f)
    raise FileNotFoundError(name)


# --------------------------------------------------------------- 每首曲目
def _song_worker(name):
    """处理单曲(供进程池并行调用), 返回 {'row':...} 或 {'bad':...}"""
    import librosa
    lib = load_lib()
    if True:
        path = song_path(name)
        info = ca.analyze_audio(path)
        if not info.get("ok"):
            return {"bad": {"曲目": name, "问题": info.get("err")}}
        y, sr = librosa.load(path, sr=SR, mono=True)
        np.save(os.path.join(OUT, "audio_22k", name + ".npy"), y.astype(np.float32))
        beats = np.asarray(info["beat_times"])
        feats, times, in_dance, n_bars = compute_features(y, sr, info)
        np.savez_compressed(os.path.join(OUT, "feats", name + ".npz"),
                            feats=feats, times=times, in_dance=in_dance,
                            beat_times=beats, start_idx=np.int32(info["start_idx"]),
                            downbeat_phase=np.int32(info["downbeat_phase"]),
                            bpm=np.float32(info["bpm"]), bpm_raw=np.float32(info["bpm_raw"]),
                            ibi=np.float32(info["ibi"]), n_bars=np.int32(n_bars),
                            duration=np.float32(info["duration"]), start_hint=str(info.get("start_hint", "")))
        for tag, cdir in (("emo", CHOREO_EMO), ("trad", CHOREO_TRAD)):
            segs = read_choreo(os.path.join(cdir, name + ".csv"), beats)
            tokens = segs_to_tokens(segs, n_bars)
            json.dump({"song": name, "label_version": tag, "bpm": round(float(info["bpm"]), 2),
                       "start_s": round(float(beats[info["start_idx"]]), 3), "n_bars": n_bars,
                       "tokens": tokens, "segments": segs},
                      open(os.path.join(OUT, "labels", "%s_%s.json" % (name, tag)), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        segs_emo = json.load(open(os.path.join(OUT, "labels", name + "_emo.json"), encoding="utf-8"))["segments"]
        poses_all, trans_all, frames_meta = [], [], []
        anchor = np.zeros(3, np.float32)
        prev_q_end = None
        cursor = 0
        for s in segs_emo:
            clip = lib[s["action"]]
            n_out = max(1, int(round((s["t1"] - s["t0"]) * FPS_MOT)))
            P = resample_aa(clip["poses"], n_out)
            Tr = resample_lin(clip["trans"], n_out)
            q_root = Rotation.from_rotvec(P[:, :3].astype(np.float64))
            if prev_q_end is not None:
                q_corr = Rotation.from_quat(prev_q_end) * Rotation.from_rotvec(P[0, :3].astype(np.float64)).inv()
                R = q_corr.as_matrix().astype(np.float32)
                Tr = (Tr - Tr[0]) @ R.T + Tr[0]
                q_root = q_corr * q_root
            P[:, :3] = q_root.as_rotvec().astype(np.float32)
            Tr = Tr - Tr[0] + anchor
            anchor = Tr[-1].copy()
            prev_q_end = q_root[-1].as_quat().ravel()
            poses_all.append(P)
            trans_all.append(Tr)
            frames_meta.append({"action": s["action"], "t0": s["t0"], "t1": s["t1"],
                                "f0": cursor, "f1": cursor + n_out, "bars": s["bars"]})
            cursor += n_out
        POSES = np.concatenate(poses_all, 0)
        TRANS = np.concatenate(trans_all, 0)
        np.savez_compressed(os.path.join(OUT, "motion", "song", name + ".npz"),
                            poses=POSES, trans=TRANS, fps=np.int32(FPS_MOT),
                            segments=json.dumps(frames_meta, ensure_ascii=False),
                            source="emo", fpb=np.int32(FPB))
        return {"row": {"曲目": name, "时长(s)": round(float(info["duration"]), 2),
                        "BPM": round(float(info["bpm"]), 1), "起舞点(s)": round(float(beats[info["start_idx"]]), 2),
                        "可用八拍": n_bars, "已编排八拍": sum(s["bars"] for s in segs_emo),
                        "动作段数": len(segs_emo), "动作帧数": int(POSES.shape[0]),
                        "特征帧数": int(feats.shape[0]), "特征维度": int(feats.shape[1])}}


def step_song(workers=None):
    from multiprocessing import Pool, cpu_count
    songs = song_list()
    workers = workers or min(24, max(1, cpu_count() // 4))
    log("  并行 %d 进程处理 %d 首曲目 ..." % (workers, len(songs)))
    rows, bad = [], []
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_song_worker, songs), 1):
            if "bad" in res:
                bad.append(res["bad"]); log("  ! %s" % res["bad"])
            else:
                rows.append(res["row"])
            if i % 10 == 0 or i == len(songs):
                log("  [%d/%d] 完成" % (i, len(songs)))
    rows.sort(key=lambda r: r["曲目"])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "meta", "songs.csv"), index=False, encoding="utf-8-sig")
    json.dump(songs, open(os.path.join(OUT, "meta", "_songs.json"), "w", encoding="utf-8"), ensure_ascii=False)
    if bad:
        pd.DataFrame(bad).to_csv(os.path.join(OUT, "meta", "bad_songs.csv"), index=False, encoding="utf-8-sig")
    log("  完成 %d 首, 失败 %d" % (len(rows), len(bad)))


# --------------------------------------------------------------- 张量视图
def _bar_frames(times, beats, start, n_bars, ibi):
    out = []
    for k in range(n_bars):
        i0 = start + k * 8
        t0 = beats[i0]
        t1 = beats[i0 + 8] if i0 + 8 < len(beats) else beats[-1] + ibi
        f0 = int(np.searchsorted(times, t0, side="left"))
        f1 = int(np.searchsorted(times, t1, side="left"))
        out.append((max(f0, 0), max(min(f1, len(times)), max(f0, 0) + 1)))
    return out


def _resample_frames(F, n):
    T = len(F)
    if T == n:
        return F
    t = np.linspace(0.0, T - 1.0, n)
    idx = np.arange(T, dtype=np.float64)
    return np.stack([np.interp(t, idx, F[:, c]) for c in range(F.shape[1])], 1)


def step_tensors():
    songs = song_list()
    idx_rows, X1, Y1, X3, Y3, idx3 = [], [], [], [], [], []
    for name in songs:
        z = np.load(os.path.join(OUT, "feats", name + ".npz"), allow_pickle=True)
        feats, times = z["feats"], z["times"]
        beats, start = z["beat_times"], int(z["start_idx"])
        n_bars, ibi = int(z["n_bars"]), float(z["ibi"])
        bfs = _bar_frames(times, beats, start, n_bars, ibi)
        for tag in ("emo", "trad"):
            lab = json.load(open(os.path.join(OUT, "labels", "%s_%s.json" % (name, tag)), encoding="utf-8"))
            tokens = lab["tokens"]
            np.savez_compressed(os.path.join(OUT, "tensor", "seq", "%s_%s.npz" % (name, tag)),
                                feats=feats.astype(np.float16), times=times.astype(np.float32),
                                in_dance=z["in_dance"].astype(np.float16), tokens=np.array(tokens),
                                bar_t0=np.array([beats[start + k * 8] for k in range(n_bars)], np.float32),
                                bar_t1=np.array([beats[start + k * 8 + 8] if start + k * 8 + 8 < len(beats)
                                                 else beats[-1] + ibi for k in range(n_bars)], np.float32),
                                bpm=z["bpm"], start_s=np.float32(beats[start]), label_version=tag)
            if tag != "emo":
                continue
            for k, tok in enumerate(tokens):
                if tok not in VOCAB:
                    continue
                f0, f1 = bfs[k]
                x1 = _resample_frames(feats[f0:f1], 32)
                X1.append(x1.astype(np.float16))
                Y1.append(VOCAB.index(tok))
                row = {"song": name, "bar": k + 1,
                       "t0": float(beats[start + k * 8]),
                       "t1": float(beats[start + k * 8 + 8]) if start + k * 8 + 8 < len(beats) else float(beats[-1] + ibi),
                       "action": tok, "label": VOCAB.index(tok)}
                idx_rows.append(row)
                if 1 <= k <= n_bars - 2:
                    x3 = np.concatenate([_resample_frames(feats[bfs[k - 1][0]:bfs[k - 1][1]], 32), x1,
                                         _resample_frames(feats[bfs[k + 1][0]:bfs[k + 1][1]], 32)], 0)
                    X3.append(x3.astype(np.float16))
                    Y3.append(VOCAB.index(tok))
                    idx3.append(row)
    X1 = np.stack(X1); X3 = np.stack(X3)
    np.save(os.path.join(OUT, "tensor", "win1", "X.npy"), X1)
    np.save(os.path.join(OUT, "tensor", "win1", "y.npy"), np.array(Y1, np.int64))
    pd.DataFrame(idx_rows).to_csv(os.path.join(OUT, "tensor", "win1", "index.csv"), index=False, encoding="utf-8-sig")
    np.save(os.path.join(OUT, "tensor", "win3", "X.npy"), X3)
    np.save(os.path.join(OUT, "tensor", "win3", "y.npy"), np.array(Y3, np.int64))
    pd.DataFrame(idx3).to_csv(os.path.join(OUT, "tensor", "win3", "index.csv"), index=False, encoding="utf-8-sig")
    log("  win1 %s   win3 %s" % (X1.shape, X3.shape))


# --------------------------------------------------------------- meta
def step_meta():
    songs = song_list()
    folds = {}
    for k in range(5):
        test = songs[k::5]
        folds["fold_%d" % k] = {"test": test, "train": [s for s in songs if s not in test]}
    json.dump(folds, open(os.path.join(OUT, "meta", "splits_5fold.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    def style(n):
        if ("土家" in n) or ("摆手" in n) or ("酉水" in n) or ("百福司" in n) or ("清江" in n) or ("乃哟乃" in n):
            return "土家"
        if ("湖北" in n) or ("民歌" in n) or ("龙船调" in n) or ("幸福歌" in n):
            return "湖北民歌"
        return "其他"
    st = {}
    for s in songs:
        st.setdefault(style(s), []).append(s)
    json.dump(st, open(os.path.join(OUT, "meta", "splits_style.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    json.dump({v: i for i, v in enumerate(VOCAB)},
              open(os.path.join(OUT, "meta", "label_vocab.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"bars_per_label": BARS, "fps_motion": FPS_MOT, "frames_per_bar": FPB,
               "audio_sr": SR, "feature_hop": HOP, "feature_fps": SR / HOP, "n_channels": 59,
               "feature_channels": ["mfcc20", "dmfcc20", "chroma_cqt12", "tempogram3",
                                    "onset1", "rms1", "bar_energy1", "beat_phase1"],
               "recon": {"fps": FPS_MOT, "fpb": FPB, "inplace": False, "orient_continuity": True,
                         "trans_reanchor": True, "pose_interp": "quaternion_slerp",
                         "trans_interp": "linear",
                         "note": "每段先由动作库重采样到 round((t1-t0)*30) 帧; 朝向对齐上一段末帧; Th 相对化后重锚定"}},
              open(os.path.join(OUT, "meta", "recon_config.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    test0 = set(folds["fold_0"]["test"])
    acc = np.zeros(59, np.float64); acc2 = np.zeros(59, np.float64); n = 0
    for s in songs:
        if s in test0:
            continue
        f = np.load(os.path.join(OUT, "feats", s + ".npz"), allow_pickle=True)["feats"].astype(np.float64)
        acc += f.sum(0); acc2 += (f ** 2).sum(0); n += f.shape[0]
    mean = acc / n
    std = np.sqrt(np.maximum(acc2 / n - mean ** 2, 1e-8))
    json.dump({"mean": mean.tolist(), "std": std.tolist(), "n_frames": int(n)},
              open(os.path.join(OUT, "meta", "norm_stats.json"), "w", encoding="utf-8"), indent=1)
    log("  splits / vocab / recon_config / norm_stats (n=%d)" % n)


# --------------------------------------------------------------- 视频
def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP",
                                       "Noto Sans CJK TC", "Droid Sans Fallback", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _project(kps, az=20.0, el=10.0):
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


def render_video(kps, out_path, fps=FPS_MOT, texts=None, title="", dpi=80, figsize=(6.0, 6.0),
                 progress=None, lims=None):
    plt = _setup_mpl()
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection
    xy, depth = _project(kps)
    if lims is None:
        okf = np.isfinite(xy).all(-1).all(-1)
        vals = xy[okf].reshape(-1, 2) if okf.any() else np.zeros((1, 2))
        lo, hi = np.percentile(vals, 0.5, axis=0), np.percentile(vals, 99.5, axis=0)
    else:
        lo, hi = np.asarray(lims[0], float), np.asarray(lims[1], float)
    pad = 0.12 * np.maximum(hi - lo, 1e-3)
    lo, hi = lo - pad, hi + pad
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.axis("off")
    fig.patch.set_facecolor("#0f1318"); ax.set_facecolor("#0f1318")
    lc = LineCollection([], linewidths=3.2, colors="#54c8ff")
    ax.add_collection(lc)
    sc = ax.scatter(xy[0, :, 0], xy[0, :, 1], s=16, c="#ffd166", zorder=3)
    ax.text(0.03, 0.97, title, transform=ax.transAxes, color="w", fontsize=13, va="top")
    t2 = ax.text(0.03, 0.91, "", transform=ax.transAxes, color="#7ee2a8", fontsize=12, va="top")
    t3 = ax.text(0.03, 0.86, "", transform=ax.transAxes, color="#9aa7b4", fontsize=10, va="top")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    w = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24"])
    with w.saving(fig, out_path, dpi=dpi) as writer:
        for i in range(len(xy)):
            lc.set_segments([[xy[i, a], xy[i, b]] for a, b in BONES])
            sc.set_offsets(xy[i])
            if texts is not None:
                t2.set_text(texts[i][0])
                t3.set_text(texts[i][1] if len(texts[i]) > 1 else "")
            writer.grab_frame()
            if progress and i % 500 == 0:
                log("    frame %d/%d" % (i, len(xy)))
    plt.close(fig)


def _safe(name):
    return name.replace("/", "_")


def mux_audio(video_path, audio_npy, out_path, sr=SR):
    """把 22050Hz 原始音轨合进视频(视频流直接 copy, 不重新编码)"""
    import subprocess, tempfile
    import soundfile as sf
    y = np.load(audio_npy)
    tmpwav = os.path.join(tempfile.gettempdir(), "dsh_mux_%d.wav" % os.getpid())
    sf.write(tmpwav, np.asarray(y, np.float32), sr, subtype="PCM_16")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-i", tmpwav,
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
           "-c:a", "aac", "-b:a", "128k", "-shortest", out_path]
    subprocess.run(cmd, check=True)
    os.remove(tmpwav)


def step_video(pick=None, with_lib=True):
    lib = load_lib()
    kps_all, texts = [], []
    for label in (VOCAB if with_lib else []):
        K = lib[label]["keypoints3d"]
        bars = BARS[label]
        for i in range(len(K)):
            kps_all.append(K[i])
            texts.append(("%s   共 %d 个八拍" % (label, bars),
                          "第 %d/%d 个八拍    帧 %d/%d    t = %.2f s"
                          % (min(int(i / FPB) + 1, bars), bars, i + 1, len(K), i / FPS_MOT)))
    if with_lib:
        log("  渲染动作库合集 %d 帧 ..." % len(kps_all))
        render_video(np.stack(kps_all), os.path.join(OUT, "videos", "动作库_归一化_合集.mp4"),
                     title="摆手舞动作库 (归一化: 每八拍 210 帧 @30fps)", texts=texts, progress=True)
        log("  videos/动作库_归一化_合集.mp4")

    if pick is None:
        pick = ["白致瑶 - 土家摆手舞_L", "操奕恒 - 走进土家族_L", "万莉 - 数蛤蟆_L"]
    for name in pick:
        p = os.path.join(OUT, "motion", "song", name + ".npz")
        if not os.path.exists(p):
            log("  跳过(无动作):", name); continue
        z = np.load(p, allow_pickle=True)
        trans = z["trans"]
        segs = json.loads(str(z["segments"]))
        kps = []
        for s in segs:
            n_out = s["f1"] - s["f0"]
            holder = lib[s["action"]]["keypoints3d"]
            K = resample_lin(holder.reshape(len(holder), -1), n_out).reshape(n_out, 25, 3)
            K = K - K[0, 8, :] + trans[s["f0"]]
            kps.append(K)
        K_dance = np.concatenate(kps, 0)

        # ---- 与歌曲等长: [前奏 空] + [舞蹈] + [结尾 空], 时间轴 == 歌曲时间轴 ----
        fz = np.load(os.path.join(OUT, "feats", name + ".npz"), allow_pickle=True)
        dur = float(fz["duration"])
        start_s = float(fz["beat_times"][int(fz["start_idx"])])
        intro_n = int(round(start_s * FPS_MOT))
        total_n = int(round(dur * FPS_MOT))
        K_full = np.full((total_n, 25, 3), np.nan, np.float32)
        end_n = min(total_n, intro_n + len(K_dance))
        K_full[intro_n:end_n] = K_dance[:end_n - intro_n]

        texts = []
        for i in range(total_n):
            t = i / FPS_MOT
            if i < intro_n:
                texts.append(("前奏(未起舞)", "t = %.2f / %.2f s" % (t, dur)))
            elif i >= end_n:
                texts.append(("舞蹈结束", "t = %.2f / %.2f s" % (t, dur)))
            else:
                texts.append(("", "t = %.2f / %.2f s" % (t, dur)))
        for seg in segs:
            nfr = seg["f1"] - seg["f0"]
            for i in range(nfr):
                gi = intro_n + seg["f0"] + i
                if gi >= end_n:
                    break
                bi = min(int(i / max(1e-9, nfr / seg["bars"])) + 1, seg["bars"])
                texts[gi] = ("%s   (%d 个八拍)   段起点 %.2f s" % (seg["action"], seg["bars"], seg["t0"]),
                             "第 %d/%d 个八拍    t = %.2f / %.2f s" % (bi, seg["bars"], gi / FPS_MOT, dur))

        okf = np.isfinite(K_dance).all(-1).all(-1)
        xy, _ = _project(K_dance)
        vals = xy[np.isfinite(xy).all(-1).all(-1)].reshape(-1, 2)
        lims = (np.percentile(vals, 0.5, axis=0), np.percentile(vals, 99.5, axis=0))

        raw = os.path.join(OUT, "videos", "_tmp_" + _safe(name) + ".mp4")
        out = os.path.join(OUT, "videos", "整曲演示_" + _safe(name) + ".mp4")
        log("  渲染整曲 %s (前奏 %d + 舞蹈 %d + 结尾 %d 帧 = %.1f s) ..."
            % (name, intro_n, end_n - intro_n, total_n - end_n, total_n / FPS_MOT))
        render_video(K_full, raw, title=name, texts=texts, progress=True, lims=lims)
        mux_audio(raw, os.path.join(OUT, "audio_22k", name + ".npy"), out)
        os.remove(raw)
        log("  videos/" + os.path.basename(out))


# --------------------------------------------------------------- 统计
def step_stats():
    songs = song_list()
    rows = []
    for name in songs:
        lab = json.load(open(os.path.join(OUT, "labels", name + "_emo.json"), encoding="utf-8"))
        tok = lab["tokens"]
        r = {"曲目": name, "八拍数": len(tok)}
        for k in VOCAB:
            r[k] = tok.count(k)
        rows.append(r)
    df = pd.DataFrame(rows)
    tot = int(df["八拍数"].sum())
    L = ["# 数据集统计", "",
         "- 曲目数: %d" % len(songs),
         "- 八拍级样本总数(情绪版): %d" % tot,
         "- 每曲八拍数: min %d / median %d / max %d" % (df["八拍数"].min(), df["八拍数"].median(), df["八拍数"].max()),
         "", "## 类别分布", "", "| 动作 | 八拍数 | 占比 |", "|---|---|---|"]
    for k in VOCAB:
        L.append("| %s | %d | %.1f%% |" % (k, int(df[k].sum()), 100.0 * df[k].sum() / tot))
    L += ["", "## 动作库归一化 (fps=30, 每八拍 210 帧)", ""]
    li = pd.read_csv(os.path.join(OUT, "motion", "_lib_index.csv"))
    L.append(li.to_string(index=False))
    L += ["", "## 张量形状", ""]
    for sub in ("win1", "win3"):
        p = os.path.join(OUT, "tensor", sub, "X.npy")
        if os.path.exists(p):
            L.append("- tensor/%s/X.npy = %s" % (sub, np.load(p, mmap_mode="r").shape))
    L += ["", "## 类别先验(最常见基线)", "",
          "| 动作 | 占比 |", "|---|---|"]
    for k in VOCAB:
        L.append("| %s | %.1f%% |" % (k, 100.0 * df[k].sum() / tot))
    open(os.path.join(OUT, "meta", "STATS.md"), "w", encoding="utf-8").write("\n".join(L))
    log("  meta/STATS.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="motion song tensors meta stats")
    ap.add_argument("--video-songs", default="")
    ap.add_argument("--no-lib-video", action="store_true", help="跳过动作库合集视频")
    a = ap.parse_args()
    steps = a.steps.split()
    mkdirs()
    order = {"motion": step_motion, "song": step_song, "tensors": step_tensors,
             "meta": step_meta, "stats": step_stats}
    for s in steps:
        if s == "video":
            continue
        if s not in order:
            log("未知步骤", s); continue
        t = time.time(); log("=== %s ===" % s)
        order[s]()
        log("    %.1fs" % (time.time() - t))
    if "video" in steps:
        t = time.time(); log("=== video ===")
        picks = [x for x in a.video_songs.split("||") if x] or None
        step_video(picks, with_lib=not a.no_lib_video)
        log("    %.1fs" % (time.time() - t))


if __name__ == "__main__":
    main()
