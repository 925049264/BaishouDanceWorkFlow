
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
摆手舞自动编舞分析器 (v2)
====================================================
流程: 读取音频 -> 节拍/BPM 检测 -> 起舞起点定位 -> 八拍网格 + 强拍相位对齐
      -> 音乐能量分析 -> 按 9 模块规则排布动作(自动插入过渡八拍) -> 输出时间轴编舞表

用法:
    python3 choreo_analyzer.py                 # 处理当前目录所有音频, 传统顺序模式
    python3 choreo_analyzer.py --mode energy   # 情绪适配模式(保留模块结构)
    python3 choreo_analyzer.py a.mp3 b.ogg     # 只处理指定文件
"""
from __future__ import annotations
import argparse, os, sys, math, itertools
import numpy as np
import pandas as pd
import librosa

SR = 22050
HOP = 512
AUDIO_EXT = {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".aac", ".opus", ".wma"}

# ============ 用户定义的摆手舞动作库(9 个动作, 强度沿用原始方案 1~4) ============
DANCE_MODULES = [
    {"name": "双摆", "bapan": 4, "intensity": 2},
    {"name": "播种", "bapan": 2, "intensity": 1},
    {"name": "擦背", "bapan": 4, "intensity": 2},
    {"name": "推磨", "bapan": 2, "intensity": 3},
    {"name": "丰收", "bapan": 4, "intensity": 4},
    {"name": "比脚", "bapan": 4, "intensity": 3},
    {"name": "磨鹰", "bapan": 2, "intensity": 4},
    {"name": "单摆", "bapan": 1, "intensity": 1},
]
TRANSITION = {"name": "变换动作", "bapan": 1, "intensity": 1}


# ------------------------------------------------------------------ 音频分析
def load_audio(path: str):
    y, sr = librosa.load(path, sr=SR, mono=True)
    return y, sr


def _fix_tempo_octave(tempo: float, beat_times: np.ndarray):
    """BPM 倍频/半频校正: 把舞蹈拍速拉回 68~165 的合理区间。"""
    t = float(tempo)
    bt = np.asarray(beat_times, dtype=float)
    guard = 0
    while t < 68.0 and guard < 3:                        # 拍速过慢 -> 细分(插入中点)
        if len(bt) < 4:
            break
        bt = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2.0]))
        t *= 2.0
        guard += 1
    guard = 0
    while t > 165.0 and guard < 3:                       # 拍速过快 -> 合并(隔拍取样)
        if len(bt) < 8:
            break
        bt = bt[::2]
        t /= 2.0
        guard += 1
    return t, bt


def _beat_windows(beat_times: np.ndarray, n_frames: int, sr: int):
    """每个舞蹈拍的帧区间 [start, end)。"""
    idx = np.clip(np.round(librosa.time_to_frames(beat_times, sr=sr, hop_length=HOP)).astype(int), 0, n_frames - 1)
    ends = np.append(idx[1:], n_frames)
    return idx, np.maximum(ends, idx + 1)


def _segment_mean(curve: np.ndarray, starts: np.ndarray, ends: np.ndarray):
    out = np.zeros(len(starts), dtype=float)
    for i in range(len(starts)):
        s, e = int(starts[i]), int(ends[i])
        out[i] = float(np.mean(curve[s:e])) if e > s else float(curve[min(s, len(curve) - 1)])
    return out


def analyze_audio(path: str) -> dict:
    y, sr = load_audio(path)
    duration = len(y) / sr

    # 1) 基础节拍检测
    tempo_raw, beat_frames = librosa.beat.beat_track(
        y=y, sr=sr, hop_length=HOP, start_bpm=110, tightness=100, trim=False
    )
    tempo_raw = float(np.atleast_1d(tempo_raw)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)

    # 2) BPM 倍半频校正 + 舞蹈拍网格
    tempo, beat_times = _fix_tempo_octave(tempo_raw, beat_times)
    beat_times = np.asarray(beat_times, dtype=float)
    if len(beat_times) < 8:
        return {"ok": False, "err": "节拍检测失败(拍数不足)", "duration": duration,
                "bpm_raw": tempo_raw, "bpm": tempo}

    # 3) 特征: 短时能量 + 低频(强拍)能量 + 起音强度
    rmse = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    bass = S[freqs < 250.0].sum(axis=0)
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)

    n_frames = min(len(rmse), S.shape[1], len(oenv))
    rmse, bass, oenv = rmse[:n_frames], bass[:n_frames], oenv[:n_frames]

    bstart, bend = _beat_windows(beat_times, n_frames, sr)
    beat_e = _segment_mean(rmse, bstart, bend)          # 每拍能量
    beat_bass = _segment_mean(bass, bstart, bend)       # 每拍低频
    beat_onset = _segment_mean(oenv, bstart, bend)

    ibi = float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else 0.5

    # 4) 八拍强拍相位: 找 8 拍循环里低频最强的位置作为"第 1 拍"
    phase, phase_scores = 0, {}
    if len(beat_times) >= 32:
        zb = (beat_bass - beat_bass.mean()) / (beat_bass.std() + 1e-9)
        zo = (beat_onset - beat_onset.mean()) / (beat_onset.std() + 1e-9)
        for p in range(8):
            idx = np.arange(p, len(beat_times), 8)
            if len(idx) < 3:
                continue
            phase_scores[p] = float(np.mean(zb[idx]) * 0.6 + np.mean(zo[idx]) * 0.4)
        if phase_scores:
            phase = max(phase_scores, key=phase_scores.get)

    # 5) 起舞起点: 跳过前奏 —— 以"前奏相对歌身能量明显偏低"的安静段为前奏
    ref = float(np.percentile(beat_e, 90)) + 1e-9          # 用 p90 而非最大值, 抗单点爆音
    e_norm = beat_e / ref
    n_bars = len(beat_e) // 8
    prof = np.array([float(np.mean(e_norm[i * 8:(i + 1) * 8])) for i in range(n_bars)]) if n_bars else np.array([1.0])
    body = float(np.median(prof[len(prof) // 4:])) if n_bars >= 8 else float(np.median(prof))
    quiet_thr = 0.5 * body
    i = 0
    while i < n_bars and prof[i] < quiet_thr:
        i += 1
    start_bar = min(i, max(0, n_bars - 1))
    start_full = start_bar * 8
    hint = ""
    if start_bar > 0:
        hint = f"自动跳过前 {start_bar} 个八拍前奏"
    if n_bars and start_bar > 0.3 * n_bars:
        hint = (hint + "; " if hint else "") + "前奏偏长或弱起, 建议人工复核"
    if start_bar == 0:
        hint = "开头即主干, 未跳过前奏"
    # 对齐到八拍网格(强拍相位)
    start_idx = start_full + ((phase - start_full) % 8)

    # 6) 区域能量分级(1 低 / 2 中 / 3 高), 用起舞点之后的统计
    region = beat_e[start_idx:] if start_idx < len(beat_e) else beat_e
    if len(region) < 8:
        region = beat_e
    q30, q70 = np.percentile(region, 30), np.percentile(region, 70)
    lvl = np.ones(len(beat_e), dtype=int)
    lvl[beat_e > q30] = 2
    lvl[beat_e > q70] = 3

    return {
        "ok": True, "duration": duration, "sr": sr, "y_len": len(y),
        "bpm_raw": tempo_raw, "bpm": tempo, "ibi": ibi,
        "beat_times": beat_times, "beat_e": beat_e, "beat_level": lvl,
        "downbeat_phase": phase, "start_idx": int(min(start_idx, len(beat_times) - 1)),
        "phase_scores": phase_scores, "n_beats": len(beat_times), "start_hint": hint,
        "bar_profile": prof,
        "total_bapan": (len(beat_times) - int(start_idx)) // 8,
    }


# --------------------------------------------------------------- 动作排布
def _cycle_units():
    """一个完整循环: 每个动作之前都有 1 个八拍的"变换动作"。"""
    units = []
    for i, m in enumerate(DANCE_MODULES):
        units.append(dict(TRANSITION, kind="过渡", pos=f"第{i+1}动作前"))
        units.append(dict(m, kind="主题", pos=f"第{i+1}动作"))
    return units


CYCLE_LEN = sum(u["bapan"] for u in _cycle_units())


def _layer_energy(beat_level, b0, b1):
    seg = beat_level[b0:b1]
    return float(np.mean(seg)) if len(seg) else 2.0


def _energy_to_rank(e):
    return 1.0 if e < 1.6 else (2.5 if e < 2.5 else 4.0)


def _order_by_energy(mods, levels):
    """情绪模式: 把动作按强度重排, 使重动作落在音乐能量高的位置(模块长度不变)。"""
    order = sorted(range(len(mods)), key=lambda i: mods[i]["intensity"])
    lens = [mods[i]["bapan"] for i in order]
    cum = np.cumsum([0] + lens)
    n = len(levels)
    slot = []
    for j in range(len(order)):
        a, b = min(cum[j], n), min(cum[j + 1], n)
        slot.append(float(np.mean(levels[a:b])) if b > a else 2.0)
    # 相邻交换修正: 能量高的位置放强度高的动作
    for _ in range(4):
        changed = False
        for j in range(len(order) - 1):
            before = abs(mods[order[j]]["intensity"] - slot[j]) + abs(mods[order[j+1]]["intensity"] - slot[j+1])
            after = abs(mods[order[j+1]]["intensity"] - slot[j]) + abs(mods[order[j]]["intensity"] - slot[j+1])
            if after + 1e-9 < before:
                order[j], order[j+1] = order[j+1], order[j]
                lens[j], lens[j+1] = lens[j+1], lens[j]
                cum = np.cumsum([0] + lens)
                slot = []
                for q in range(len(order)):
                    a, b = min(cum[q], n), min(cum[q+1], n)
                    slot.append(float(np.mean(levels[a:b])) if b > a else 2.0)
                changed = True
        if not changed:
            break
    return [mods[i] for i in order]


def build_choreography(info, mode="traditional", indent_start=True):
    bt = info["beat_times"]
    lvl = info["beat_level"]
    ibi = info["ibi"]
    n = len(bt)
    beat = info["start_idx"]
    bar = 1                                     # 从起舞点数的第几个八拍
    rows = []
    cycle_no = 1
    idx_in_cycle = 0
    remaining = (n - beat) // 8
    units = _cycle_units()
    guard = 0

    while remaining > 0 and guard < 5000:
        guard += 1
        u = units[idx_in_cycle % len(units)]
        need = u["bapan"]
        if need > remaining:
            # 尾部塞不下 -> 找能塞下的最短模块, 收尾用单摆/过渡
            tail_choices = sorted([m for m in DANCE_MODULES if m["bapan"] <= remaining],
                                  key=lambda m: m["bapan"])
            tail_choices = [dict(m, kind="主题(收尾)") for m in tail_choices]
            if not tail_choices:
                break
            u, need = tail_choices[0], tail_choices[0]["bapan"]

        # 情绪模式: 每轮开始时按该轮音乐能量重排动作(过渡位置不变)
        if mode == "energy" and idx_in_cycle > 0 and idx_in_cycle % len(units) == 0:
            cycle_no += 1
            cyc_beats = min(sum(x["bapan"] for x in units) * 8, n - beat)
            cyc_lvl = lvl[beat:beat + cyc_beats]
            perm = _order_by_energy(DANCE_MODULES, cyc_lvl)
            units = []
            for i, m in enumerate(perm):
                units.append(dict(TRANSITION, kind="过渡", pos=f"第{i+1}动作前"))
                units.append(dict(m, kind="主题", pos=f"第{i+1}动作"))
            u = units[idx_in_cycle % len(units)]
            need = u["bapan"]
            if need > remaining:
                break

        b0, b1 = beat, beat + need * 8
        b1 = min(b1, n)
        t0 = float(bt[b0])
        t1 = float(bt[b1]) if b1 < n else float(bt[-1] + ibi)
        e = _layer_energy(lvl, b0, b1)
        amp = int(np.clip(round(0.6 * u["intensity"] + 0.4 * _energy_to_rank(e)), 1, 4))
        note = []
        if u["kind"] == "过渡" and len(rows) == 0:
            note.append("起势过渡")
        if u["kind"] == "过渡" and len(rows) > 0:
            note.append("衔接下一动作")
        if "收尾" in u["kind"]:
            note.append("音乐剩余八拍不足,收势结束")
        if u["kind"] == "主题" and abs(u["intensity"] - _energy_to_rank(e)) >= 2:
            note.append("音乐能量偏高,可加幅度" if _energy_to_rank(e) > u["intensity"] else "音乐能量偏低,宜收幅度")
        rows.append({
            "循环轮次": idx_in_cycle // len(units) + 1,
            "序号": len(rows) + 1,
            "动作名称": u["name"],
            "动作类型": u["kind"],
            "动作位置": u.get("pos", ""),
            "八拍范围": f"{bar}-{bar + need - 1}",
            "八拍数": need,
            "起始拍": b0 + 1,
            "开始时间(s)": round(t0, 2),
            "结束时间(s)": round(t1, 2),
            "时长(s)": round(t1 - t0, 2),
            "动作强度(1-4)": u["intensity"],
            "音乐能量(1-3)": int(round(e)),
            "建议幅度(1-4)": amp,
            "备注": "; ".join(note),
        })
        beat = b1
        bar += need
        remaining -= need
        idx_in_cycle += 1

    # 收尾修正: 若最后一整段是"变换动作"却不接任何动作, 用单摆收势顶上
    if rows and rows[-1]["动作名称"] == TRANSITION["name"] and remaining == 0:
        last = rows[-1]
        n_bars = last["八拍数"]
        last["动作名称"] = "单摆"
        last["动作类型"] = "主题(收尾)"
        last["动作位置"] = "收势"
        last["动作强度(1-4)"] = 1
        last["建议幅度(1-4)"] = int(np.clip(round(0.6 * 1 + 0.4 * _energy_to_rank(last["音乐能量(1-3)"])), 1, 4))
        last["备注"] = "末尾八拍不足整循环, 以单摆收势"

    df = pd.DataFrame(rows)
    info["unused_bapan"] = remaining
    return df


# ------------------------------------------------------------------ 主流程
def process_file(path: str, mode: str, start_s: float | None = None):
    name = os.path.splitext(os.path.basename(path))[0]
    info = analyze_audio(path)
    if start_s is not None and info.get("ok"):
        bt = info["beat_times"]
        k = int(np.argmin(np.abs(bt - start_s)))
        k = k + ((info["downbeat_phase"] - k) % 8)          # 仍对齐八拍网格
        info["start_idx"] = int(min(k, len(bt) - 1))
        info["total_bapan"] = (len(bt) - info["start_idx"]) // 8
        info["start_hint"] = f"人工指定起舞点 {start_s:.1f}s(已对齐八拍网格)"
    if not info.get("ok"):
        return None, {"文件": os.path.basename(path), "状态": "失败: " + info.get("err", "未知错误")}
    df = build_choreography(info, mode=mode)
    df.attrs["profile"] = (info.get("bar_profile"), info["bpm"],
                           float(info["beat_times"][info["start_idx"]]))
    summary = {
        "文件": os.path.basename(path),
        "时长(s)": round(info["duration"], 2),
        "检测BPM(原始)": round(info["bpm_raw"], 1),
        "舞蹈拍速BPM": round(info["bpm"], 1),
        "总拍数": info["n_beats"],
        "强拍相位(0-7)": info["downbeat_phase"],
        "起舞起点(s)": round(float(info["beat_times"][info["start_idx"]]), 2),
        "起跳提示": info.get("start_hint", "") or "-",
        "可用八拍": info["total_bapan"],
        "已编排八拍": int(df["八拍数"].sum()) if len(df) else 0,
        "剩余八拍": info["unused_bapan"],
        "完整循环数": int(df["循环轮次"].max()) if len(df) else 0,
        "动作段数": len(df),
        "覆盖结束时间(s)": round(float(df["结束时间(s)"].iloc[-1]), 2) if len(df) else 0,
    }
    return df, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--mode", default="traditional", choices=["traditional", "energy"])
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--start", type=float, default=None, help="强制起舞起点(秒), 仅单曲使用时建议")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.files:
        files = [os.path.abspath(f) for f in args.files]
    else:
        files = sorted(
            os.path.join(here, f) for f in os.listdir(here)
            if os.path.splitext(f)[1].lower() in AUDIO_EXT
        )
    if not files:
        print("没有找到音频文件"); return

    outdir = args.outdir or os.path.join(here, "编舞表" if args.mode == "traditional" else "编舞表_情绪版")
    os.makedirs(outdir, exist_ok=True)

    summaries = []
    all_dfs = {}
    profiles = {}
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {os.path.basename(f)} ...", flush=True)
        try:
            df, s = process_file(f, args.mode, args.start)
        except Exception as ex:
            summaries.append({"文件": os.path.basename(f), "状态": f"异常: {ex}"})
            print("   ! ", ex, flush=True)
            continue
        if df is None:
            summaries.append(s); print("   ! ", s.get("状态"), flush=True); continue
        s["状态"] = "正常"
        summaries.append(s)
        stem = os.path.splitext(os.path.basename(f))[0]
        all_dfs[stem] = df
        info_prof = getattr(df, "attrs", {}).get("profile")
        if info_prof is not None:
            profiles[stem] = info_prof
        df.to_csv(os.path.join(outdir, stem + ".csv"), index=False, encoding="utf-8-sig")
        print(f"   BPM={s['舞蹈拍速BPM']}  起舞={s['起舞起点(s)']}s  八拍={s['已编排八拍']}/{s['可用八拍']}  段数={s['动作段数']}", flush=True)

    # ---- 每八拍能量曲线(供人工复核起舞点) ----
    env_rows = []
    for stem, (prof, bpm, st) in profiles.items():
        row = {"文件": stem, "舞蹈拍速BPM": round(bpm, 1), "起舞点(s)": round(st, 2)}
        for i, v in enumerate(prof):
            row[f"八拍{i+1}"] = round(float(v), 2)
        env_rows.append(row)
    if env_rows:
        pd.DataFrame(env_rows).to_csv(os.path.join(outdir, "_能量曲线.csv"),
                                      index=False, encoding="utf-8-sig")

    # ---- Excel 多表(一首歌一个 sheet) 与 Markdown 汇总 ----
    excel_path = os.path.join(outdir, ("摆手舞编舞表_传统版.xlsx" if args.mode == "traditional"
                                       else "摆手舞编舞表_情绪版.xlsx"))
    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as xw:
            smx = pd.DataFrame(summaries)
            smx.to_excel(xw, sheet_name="总表", index=False)
            for stem, dfi in all_dfs.items():
                nm = stem.replace("\\", "").replace("/", "").replace("*", "") \
                          .replace("?", "").replace("[", "(").replace("]", ")").replace(":", "：")[:31]
                dfi.to_excel(xw, sheet_name=nm or "sheet", index=False)
        print("Excel 已导出:", excel_path)
    except Exception as ex:
        print("Excel 导出失败:", ex)

    md_path = os.path.join(outdir, ("编舞汇总_传统版.md" if args.mode == "traditional" else "编舞汇总_情绪版.md"))
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("# 摆手舞自动编舞汇总" + ("(传统顺序模式)" if args.mode == "traditional" else "(情绪适配模式)") + "\n\n")
        fh.write(f"- 曲目数: {len(files)}\n")
        fh.write(f"- 动作库: " + "、".join(f"{m['name']}{m['bapan']}八拍" for m in DANCE_MODULES) + "\n")
        fh.write(f"- 每次动作切换前自动插入 1 个八拍「变换动作」; 一个完整循环 = {CYCLE_LEN} 个八拍\n\n")
        fh.write("## 各曲目分析\n\n")
        fh.write("| 曲目 | 时长(s) | BPM(原始) | 舞蹈拍速 | 起舞点(s) | 可用八拍 | 已编排 | 完整循环 | 动作段数 | 提示 |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for s in summaries:
            if s.get("状态") != "正常":
                fh.write(f"| {s['文件']} | 失败 | | | | | | | | {s.get('状态','')} |\n"); continue
            fh.write("| {f} | {d} | {b0} | {b1} | {st} | {tb} | {ub} | {c} | {n} | {h} |\n".format(
                f=s["文件"], d=s["时长(s)"], b0=s["检测BPM(原始)"], b1=s["舞蹈拍速BPM"],
                st=s["起舞起点(s)"], tb=s["可用八拍"], ub=s["已编排八拍"],
                c=s["完整循环数"], n=s["动作段数"], h=s.get("起跳提示", "-")))
        fh.write("\n## 每首歌的完整时间轴见同目录 CSV / Excel\n")
    print("Markdown 汇总已导出:", md_path)

    sm = pd.DataFrame(summaries)
    cols = ["文件", "时长(s)", "检测BPM(原始)", "舞蹈拍速BPM", "总拍数", "强拍相位(0-7)", "起舞起点(s)", "起跳提示",
            "可用八拍", "已编排八拍", "剩余八拍", "完整循环数", "动作段数", "覆盖结束时间(s)", "状态"]
    sm = sm.reindex(columns=[c for c in cols if c in sm.columns] + [c for c in sm.columns if c not in cols])
    sm.to_csv(os.path.join(outdir, "_总表.csv"), index=False, encoding="utf-8-sig")
    print("\n完成, 输出目录:", outdir)
    print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
