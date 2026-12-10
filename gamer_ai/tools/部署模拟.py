# -*- coding: utf-8 -*-
r"""部署模拟：按帧密集跑模型 + 模拟后处理策略，和人手按键对齐算事件指标。

为什么需要它（2026-11-09）：
    "双阈值状态机"这种东西无法靠训练集指标判断好坏 —— 它改的是**时序决策**，
    必须放到真实帧序列上跑一遍，再和"人手什么时候按的"对齐，才能看出：
      · 该按的有没有按上（事件召回）
      · 不该按的按了多少次（误按次数/分钟 —— 玩家最直观的体感）
      · 按早了/按晚了多少毫秒（触发延迟）

    这里把 6_自动玩.py 的决策循环抽出来离线跑，两种策略并排比：
      A 现状    ：argmax + 单阈值，80ms 全局最小间隔，400ms 同方向锁定
      B 状态机  ：N→动作要连续 k1 帧超 T_act；动作→N 要连续 k2 帧超 T_N

用法：
    python tools\部署模拟.py --run <模型目录> --seconds 60
    python tools\部署模拟.py --run <模型目录> --seconds 90 --thr 0.6
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
import torch.nn.functional as F

from core import dataset as D
from core import profiles as P
from core import timeline as TL
from core.model import build_model
from core.runs import pick_run

ACTION = ("A", "D", "S", "W", "G")


def load_model(run_dir):
    meta = json.load(open(os.path.join(run_dir, "model_meta.json"), encoding="utf-8"))
    labels = list(meta["labels"])
    K = int(meta["in_frames"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = build_model(K, len(labels), pretrained=False, in_channels=meta.get("in_channels"))
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck.get("model_state_dict", ck))
    return m.to(dev).eval(), meta, labels, K, dev


def match_events(pred, real, tol=0.20, lead=0.0):
    """pred/real: [(t, label)]。贪心匹配同标签、|Δt|<=tol 的，返回 (TP, 延迟列表)。

    ★ lead（链路延迟）：模型是**提前**出手的 —— 它应该在"人手按下 - lead"那一刻动作
      （lead ≈ 抓帧+推理+adb 手势 ≈ 316ms）。所以把真实按键时刻整体往前挪 lead 再比，
      否则所有正确的预测都会被判成"误按"（第一版就是这么错的）。
    """
    real = sorted((t - lead, lb) for t, lb in real); used = [False] * len(real)
    tp, delays = 0, []
    for (t, lb) in sorted(pred):
        best, best_d = -1, 1e9
        for j, (rt, rl) in enumerate(real):
            if used[j] or rl != lb:
                continue
            d = t - rt
            if abs(d) <= tol and abs(d) < best_d:
                best, best_d = j, d
        if best >= 0:
            used[best] = True
            tp += 1
            delays.append(best_d)
    return tp, delays


def policy_plain(frames, labels, probs, thr, min_gap=0.080, lockout=0.400):
    """现状策略：argmax + 阈值 + 全局最小间隔 + 同方向锁定。"""
    out, last_send, lock = [], -1e9, {}
    for i, (t, lb) in enumerate(zip(frames, labels)):
        conf = float(probs[i].max())
        if lb == "N" or conf < thr:
            continue
        if t - last_send < min_gap:
            continue
        if t < lock.get(lb, 0.0):
            continue
        out.append((t, lb))
        last_send = t
        lock[lb] = t + lockout
    return out


def policy_state(frames, labels, probs, thr_act=0.6, thr_n=0.7, k1=2, k2=3,
                 min_gap=0.080):
    """双阈值状态机：N→动作要连续 k1 帧；动作→N 要连续 k2 帧。"""
    out = []
    cnt_act, cnt_n = 0, 0
    state = "idle"
    last_send = -1e9
    cur = None
    for i, (t, lb) in enumerate(zip(frames, labels)):
        conf = float(probs[i].max())
        is_act = (lb != "N") and conf >= thr_act
        is_n = (lb == "N") and conf >= thr_n
        cnt_act = cnt_act + 1 if is_act else 0
        cnt_n = cnt_n + 1 if is_n else 0
        if state == "idle":
            if cnt_act >= k1 and t - last_send >= min_gap:
                out.append((t, lb))
                last_send = t
                state, cur = "acting", lb
                cnt_act, cnt_n = 0, 0
        else:
            if cnt_n >= k2:
                state, cur = "idle", None
                cnt_act, cnt_n = 0, 0
    return out


def policy_state2(frames, labels, probs, thr_act=0.6, thr_n=0.7, k1=2, k2=3,
                  min_gap=0.080):
    """状态机 C：和 B 一样有双阈值，但 acting 状态下**允许直接切换到别的动作**
    （连续 k1 帧是另一个类别即可），不需要先回 N。
    否则 WS/AA 这种连按会被"必须连续 k2 帧 N"卡死 —— 实测 B 只按出 11 次就是这原因。"""
    out = []
    cnt = {}
    state = "idle"
    last_send = -1e9
    for i, (t, lb) in enumerate(zip(frames, labels)):
        conf = float(probs[i].max())
        if lb == "N":
            cnt_n = cnt.get("N", 0) + (1 if conf >= thr_n else 0)
        else:
            cnt_n = 0
        # N 连续帧计数（用于切回 idle）
        cnt["N"] = cnt_n
        is_act = (lb != "N") and conf >= thr_act
        cnt[lb] = cnt.get(lb, 0) + 1 if is_act else 0
        if state == "idle":
            if is_act and cnt[lb] >= k1 and t - last_send >= min_gap:
                out.append((t, lb)); last_send = t; state = "acting"; cnt = {}
        else:
            # 切回 idle
            if cnt["N"] >= k2:
                state = "idle"; cnt = {}
                continue
            # 切换到另一个动作（同一类不重复按，交给 min_gap / 锁定）
            if is_act and lb != labels[max(0, i - 1)] and cnt[lb] >= k1 \
                    and t - last_send >= min_gap:
                out.append((t, lb)); last_send = t; cnt = {}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="部署模拟：后处理策略 A/B")
    ap.add_argument("--run", default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--seconds", type=float, default=60.0, help="每个会话模拟多少秒的连续游玩")
    ap.add_argument("--thr", type=float, default=0.5, help="策略A 的单阈值")
    ap.add_argument("--tol", type=float, default=0.20, help="事件匹配容差（秒）")
    ap.add_argument("--latency", type=float, default=0.316,
                    help="链路延迟（秒）：预测时刻对应「人手按键 - latency」。"
                         "实测 316ms（抓帧35+推理31+adb手势约250）")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max-sessions", type=int, default=0, help="只跑前 N 个会话（0=全部）")
    a = ap.parse_args()

    prof = a.profile or P.resolve()
    run = a.run or pick_run(quiet=True, root=(P.runs_root(prof) if prof else None))
    if not run:
        print("找不到模型目录"); return 1
    model, meta, labels, K, dev = load_model(run)
    print("模型:", os.path.basename(run.rstrip("\\/")))
    tf = D.build_eval_transform(int(meta.get("img_size", 224)))
    speed_in = bool(meta.get("speed_input"))
    diff_in = bool(int(meta.get("diff_channels") or 0) > 0)   # 帧差通道（21 通道模型必须拼）

    dirs = [d for d in sorted(glob.glob(os.path.join(P.dataset_root(prof), "*")))
            if os.path.isfile(os.path.join(d, "meta.jsonl"))]
    if a.max_sessions:
        dirs = dirs[:a.max_sessions]

    cache = []
    all_real = []
    total_frames = 0
    for sd in dirs:
        name = os.path.basename(sd)
        tl = TL.build_timeline([sd])[name]
        if len(tl) < 20:
            continue
        ts = np.array([f.t for f in tl])
        ev = [m for m in TL.events_of(sd) if m["label"] in ACTION]
        if not ev:
            continue
        # ★ 找"最长的一段连续游玩"：相邻帧间隔 <= max_gap 就算连续
        #   （一开始卡 60ms 太严 —— 实测 p95 间隔正好 60ms，导致每段只有几十帧）
        max_gap = 0.15
        runs, s = [], 0
        for i in range(1, len(ts)):
            if ts[i] - ts[i - 1] > max_gap:
                runs.append((s, i))
                s = i
        runs.append((s, len(ts)))
        runs = [(x, y) for (x, y) in runs if y - x >= 60]
        if not runs:
            continue
        runs.sort(key=lambda r: ts[r[1] - 1] - ts[r[0]], reverse=True)
        i0, i1 = runs[0]
        i1 = int(np.searchsorted(ts, min(ts[i1 - 1], ts[i0] + a.seconds), "right"))
        i1 = max(i1, i0 + 60)
        if i1 - i0 < 60:
            continue
        print("      最长连续段 %.0fs（共 %d 段）" % (ts[i1-1] - ts[i0], len(runs)), flush=True)
        # 这一段的真实按键
        real = [(float(m["t_anchor"]), str(m["label"])) for m in ev
                if ts[i0] <= float(m["t_anchor"]) <= ts[i1 - 1]]
        if not real:
            continue

        # 密集推理
        qs = list(range(max(i0, K - 1), i1))
        pv = np.zeros((len(qs), len(labels)), dtype=np.float32)
        for s in range(0, len(qs), a.batch):
            chunk = qs[s:s + a.batch]
            xs = []
            for i in chunk:
                frames = [TL.read_frame(tl[ii]) for ii in range(i - K + 1, i + 1)]
                # 与训练 / 部署端共用同一个拼通道函数（帧差 + 速度）
                x = D.build_model_input(tf(D.to_video_tensor(np.stack(frames))),
                                        use_diff=diff_in, use_speed=speed_in,
                                        speed_px_s=tl[i].speed)
                xs.append(x)
            with torch.no_grad():
                pv[s:s + len(chunk)] = F.softmax(model(torch.stack(xs).to(dev)).float(), 1).cpu().numpy()
        ftimes = [ts[i] for i in qs]
        flabels = [labels[int(k)] for k in pv.argmax(1)]
        total_frames += len(qs)
        print("  [%s] 模拟 %.0fs / %d 帧，真实按键 %d 个" % (name, ts[i1 - 1] - ts[i0], len(qs), len(real)),
              flush=True)

        all_real += real
        cache.append((ftimes, flabels, pv))     # 预测缓存：后处理配置可以免费网格搜索
        TL._FRAME_CACHE.clear()

    dur_min = max(total_frames / 30.0 / 60.0, 1e-6)
    print()
    print("=" * 86)
    print("部署模拟：%d 帧（约 %.1f 分钟游玩），真实按键 %d 个" % (total_frames, dur_min, len(all_real)))
    print("=" * 86)

    def run_all(fn):
        pr = []
        for (ft, fl, pv) in cache:
            pr += fn(ft, fl, pv)
        tp, delays = match_events(pr, all_real, a.tol, a.latency)
        rec = tp / max(len(all_real), 1)
        prec = tp / max(len(pr), 1)
        f1 = 2 * rec * prec / max(rec + prec, 1e-9)
        spur = max(0, len(pr) - tp) / dur_min
        med = (np.median(delays) * 1000) if delays else float("nan")
        return dict(n=len(pr), spur=spur, rec=rec, prec=prec, f1=f1, med=med)

    grid = []
    for thr in (0.50, 0.60, 0.70, 0.80, 0.85):
        for lk in (0.25, 0.40):
            grid.append(("A 单阈值 thr=%.2f 锁定%.0fms" % (thr, lk * 1000),
                         lambda f, l, p, _t=thr, _l=lk: policy_plain(f, l, p, _t, 0.080, _l)))
    for thr in (0.40, 0.50):
        grid.append(("A 单阈值 thr=%.2f 间隔40ms" % thr,
                     lambda f, l, p, _t=thr: policy_plain(f, l, p, _t, 0.040, 0.400)))
    for k1 in (1, 2):
        for k2 in (2, 3):
            for ta, tn in ((0.50, 0.60), (0.60, 0.70)):
                grid.append(("C 状态机 k1=%d k2=%d T=%.2f/%.2f" % (k1, k2, ta, tn),
                             lambda f, l, p, _a=ta, _n=tn, _k1=k1, _k2=k2:
                             policy_state2(f, l, p, _a, _n, _k1, _k2)))
    rows = [(nm, run_all(fn)) for nm, fn in grid]
    rows.sort(key=lambda kv: -kv[1]["f1"])
    print("%-30s %6s %11s %8s %8s %7s %9s" % ("策略", "按键数", "误按/分钟", "召回", "精度", "F1", "延迟中位"))
    for nm, r in rows:
        print("%-30s %6d %11.1f %7.1f%% %7.1f%% %7.3f %8.0fms"
              % (nm, r["n"], r["spur"], 100 * r["rec"], 100 * r["prec"], r["f1"], r["med"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
