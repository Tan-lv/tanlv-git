# -*- coding: utf-8 -*-
r"""把「每个按键一条胶片条」重组成**连续帧时间轴**，并给出覆盖率报告。

为什么需要它（2026-11-09）：
    用户提出的新方案要求"存原始视频 + 按键日志，帧级唯一标签，离线重采样"。
    但现在的采集器存的是**每个按键前后 ±(save_pre,save_post) 的胶片条**，不是视频。
    好消息：相邻按键的窗口互相大量重叠（每条约 1.2 秒，按键中位间隔 0.56 秒），
    所以把这些条按时间戳拼起来，大概率能还原出一条**近似连续**的帧时间轴 ——
    那样就不用重新采集，也能做帧级标注和离线重采样。

    这个脚本只做两件事：① 拼接；② 报告覆盖率（时间跨度、最大空洞、每秒帧数）。
    不做任何标注，先把"能不能拼"这件事量清楚。
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .dataset import load_session


@dataclass
class Frame:
    t: float          # 绝对时间（秒）
    file: str         # 胶片条文件名（相对 session 根）
    idx: int          # 帧在该条里的序号
    label: str = "?"  # 帧级标签（待标注）
    sess: str = ""
    root: str = ""    # 该条所在目录（取图用）
    fw: int = 240
    fh: int = 293
    sep: int = 2
    speed: float = 0.0   # 该帧所在样本记录的速度（px/s）


def build_timeline(session_dirs: List[str], dedup_ms: float = 13.0):
    """把若干会话的胶片条拼成一条（按会话分开的）连续帧时间轴。

    返回 {会话名: [Frame...]（按时间升序）}
    dedup_ms: 同一会话里时间差小于它的帧视为同一帧（保留先出现的那条）。
    """
    out: Dict[str, List[Frame]] = {}
    for sd in session_dirs:
        name = os.path.basename(sd.rstrip("\\/"))
        samples = load_session(sd)
        frames: List[Frame] = []
        for m in samples:
            times = m.get("frame_times_ms") or []
            t0 = float(m["t_anchor"])
            for i, ms in enumerate(times):
                frames.append(Frame(t=t0 + float(ms) / 1000.0, file=m["file"],
                                    idx=i, sess=name, root=sd,
                                    fw=int(m["frame_w"]), fh=int(m["frame_h"]),
                                    sep=int(m["sep"]),
                                    speed=float(m.get("speed_px_s") or 0.0)))
        frames.sort(key=lambda f: f.t)
        # 去重：同一时刻（容差 dedup_ms）只留一帧
        dedup: List[Frame] = []
        last_t = -1e9
        for f in frames:
            if (f.t - last_t) * 1000.0 >= dedup_ms:
                dedup.append(f)
                last_t = f.t
        out[name] = dedup
    return out


def coverage_report(timeline: Dict[str, List[Frame]], fps: float = 30.0) -> Dict[str, dict]:
    """每个会话：时间跨度、帧数、理论帧数、覆盖率、最大空洞。"""
    rep = {}
    for name, fs in timeline.items():
        if len(fs) < 2:
            rep[name] = dict(n=len(fs), span=0.0, cov=0.0, max_gap=0.0, fps=0.0)
            continue
        ts = np.array([f.t for f in fs])
        span = float(ts[-1] - ts[0])
        gaps = np.diff(ts)
        rep[name] = dict(
            n=len(fs),
            span=span,
            expect=span * fps,
            cov=(len(fs) / (span * fps)) if span > 0 else 0.0,
            max_gap=float(gaps.max()),
            med_gap=float(np.median(gaps)),
            p95_gap=float(np.percentile(gaps, 95)),
            fps=len(fs) / span if span > 0 else 0.0,
        )
    return rep


def events_of(session_dir: str) -> List[dict]:
    """按键事件（就是原来的样本，每条一个按键）。"""
    return [m for m in load_session(session_dir) if m.get("label") != "?"]


# ======================================================================
#  帧级唯一标签（按 2026-11-09 方案）
# ======================================================================
def assign_frame_labels(frames: List[Frame], events: List[dict], fps: float = 30.0,
                        d_ms: float = 200.0, b_ms: float = 67.0,
                        t_act_ms: float = 67.0, l_n_hard_ms: float = 100.0) -> np.ndarray:
    """给每一帧一个**唯一**标签。规则：

      · 动作责任区 A_i = [c_i - b, c_i + T_act]，c_i = t_i - d（决策帧）
      · 两个责任区之间的空档 = N 候选区；长度 >= L_N_hard 才标 N，否则 ignore
        （短 N 不造独立样本，但帧本身留在时间轴上，窗口里照样能看到它 = 上下文）
      · 责任区互相重叠的帧 -> ignore（不硬二选一）

    返回 np.array[object]，每个元素是 'A'/'D'/'S'/'W'/'G'/'N'/'ignore'。
    """
    n = len(frames)
    ts = np.array([f.t for f in frames], dtype=np.float64)
    lab = np.array(["ignore"] * n, dtype=object)
    hit = np.zeros(n, dtype=np.int16)
    d, b, ta = d_ms / 1000.0, b_ms / 1000.0, t_act_ms / 1000.0

    zones = []
    for e in events:
        lb = str(e["label"])
        if lb == "N":            # 手动按 N 的事件，本身就是"什么都不做"，不当作动作锚点
            continue
        c = float(e["t_anchor"]) - d
        zones.append((c - b, c + ta, lb))
    zones.sort(key=lambda z: z[0])

    for (s, en, lb) in zones:
        i0 = int(np.searchsorted(ts, s, "left"))
        i1 = int(np.searchsorted(ts, en, "right"))
        for i in range(i0, i1):
            lab[i] = lb if hit[i] == 0 else "ignore"
            hit[i] += 1

    # N 候选段：责任区之间（含首尾外侧）
    segs = []
    if zones:
        segs.append((-np.inf, zones[0][0] - b))
        for (s1, e1, _l1), (s2, _e2, _l2) in zip(zones, zones[1:]):
            segs.append((e1 + b, s2 - b))
        segs.append((zones[-1][1] + b, np.inf))
    Lmin = l_n_hard_ms / 1000.0
    for (s, en) in segs:
        if en - s < Lmin:
            continue                      # 短 N：不标 N（ignore），但帧留着当上下文
        i0 = int(np.searchsorted(ts, s, "left"))
        i1 = int(np.searchsorted(ts, en, "right"))
        for i in range(i0, i1):
            if hit[i] == 0:
                lab[i] = "N"
    for f, l in zip(frames, lab):
        f.label = str(l)
    return lab


# 胶片条解码缓存（每个 DataLoader worker 各有一份，进程内独立）。
# 一条胶片条解出来是 (frame_h, 35*(frame_w+sep), 3) —— 实测 293 x 8470 x 3 ≈ 7.4 MB，
# 所以缓存 48 条 = 357 MB/worker。16G 内存的机器上 4 个 worker 就是 1.4 GB，
# 想开更多 worker 就必须把这个数调小（--strip-cache）。命中的时候每帧只要切一刀，
# 没命中就要重新解一张 0.9 MB 的 JPEG —— 这是训练慢的真正原因。
_CACHE_MAX = int(os.environ.get("GAMER_STRIP_CACHE", "48"))
_FRAME_CACHE: Dict[str, "np.ndarray"] = {}


def set_cache_size(n: int) -> None:
    """改胶片条缓存条数（0 或负数 = 不缓存，只留当前这一条）。"""
    global _CACHE_MAX
    _CACHE_MAX = max(1, int(n))
    while len(_FRAME_CACHE) > _CACHE_MAX:
        _FRAME_CACHE.pop(next(iter(_FRAME_CACHE)))


def read_frame(f: Frame) -> "np.ndarray":
    """把某一帧从它所属的胶片条里抠出来，返回 (H,W,3) uint8。"""
    from PIL import Image
    path = os.path.join(f.root, f.file)
    img = _FRAME_CACHE.get(path)
    if img is None:
        img = np.asarray(Image.open(path).convert("RGB"))
        if len(_FRAME_CACHE) >= _CACHE_MAX:   # 时间轴会跨很多条胶片条，缓存小就等于每条都重解码
            _FRAME_CACHE.pop(next(iter(_FRAME_CACHE)))
        _FRAME_CACHE[path] = img
    n_avail = max(1, (img.shape[1] - f.sep) // (f.fw + f.sep) + 1) if img.shape[1] >= f.fw else 1
    ii = min(max(0, f.idx), n_avail - 1)
    x = ii * (f.fw + f.sep)
    patch = img[0:f.fh, x:x + f.fw]
    if patch.shape[0] != f.fh or patch.shape[1] != f.fw:
        full = np.zeros((f.fh, f.fw, 3), dtype=np.uint8)
        hh, ww = min(f.fh, patch.shape[0]), min(f.fw, patch.shape[1])
        if hh > 0 and ww > 0:
            full[:hh, :ww] = patch[:hh, :ww]
        patch = full
    return patch


def dump_window(frames: List[Frame], t0: float, t1: float, ref: float = None) -> str:
    """把一段时间轴画成紧凑文本，方便肉眼核对规则。

    t0/t1 = 显示范围；ref = 时间零点（一般给"按键时刻"）。
    早于 ref 的帧显示负数，这样"决策帧在按键之前"一眼就能看出来。
    """
    ref = t0 if ref is None else ref
    sel = [f for f in frames if t0 <= f.t <= t1]
    if not sel:
        return "（这段时间没有帧）"
    out = []
    for f in sel:
        out.append("%+6.0fms %-6s" % ((f.t - ref) * 1000, f.label))
    # 每行放 6 个
    lines = []
    for i in range(0, len(out), 6):
        lines.append("  ".join(out[i:i + 6]))
    return "\n".join(lines)


def label_stats(lab: np.ndarray) -> dict:
    from collections import Counter
    c = Counter(str(x) for x in lab)
    tot = max(1, len(lab))
    return {k: (v, 100.0 * v / tot) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    prof = sys.argv[1] if len(sys.argv) > 1 else r"D:\deeplearning\make_dataset\gamer_ai\profiles\横屏_1920x1080(新酷跑)"
    dirs = [d for d in sorted(glob.glob(os.path.join(prof, "dataset", "*")))
            if os.path.isfile(os.path.join(d, "meta.jsonl"))]
    tl = build_timeline(dirs)
    rep = coverage_report(tl)
    print("%-24s %7s %9s %9s %8s %9s %9s" % ("会话", "帧数", "跨度s", "覆盖率", "最大空洞", "中位间隔", "p95间隔"))
    tot_n = 0
    for name, r in rep.items():
        tot_n += r["n"]
        print("%-24s %7d %9.1f %8.1f%% %7.0fms %8.0fms %8.0fms"
              % (name, r["n"], r["span"], 100 * r["cov"], 1000 * r["max_gap"],
                 1000 * r.get("med_gap", 0), 1000 * r.get("p95_gap", 0)))
    print("\n合计帧数 %d" % tot_n)
