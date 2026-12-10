# -*- coding: utf-8 -*-
r"""事件级评估（方案 §9）：不看帧准确率，看"动作有没有在该出手时出手"。

为什么需要它（2026-11-09）：
    帧级混淆矩阵有个致命缺陷 —— 一个 300ms 的动作只占 9 帧，判对判错在 20 万帧里
    几乎看不出来；而"N 帧被误判成动作"看起来也只是百分之几。但上线体感差别巨大。
    这里把评估换成**事件**：每个按键算一个事件，看模型有没有在它的决策帧附近
    输出那个动作，误差几帧，短 N 有没有保住，N 帧被误触发多少。

指标（对应方案 §9）：
    1. 事件召回 / 漏判：真实动作事件里，决策帧 ±tol 帧内出现过该动作的比例
    2. 事件触发延迟：第一次判出的位置 - 决策帧（帧），中位/p90
    3. 短 N 召回：长度 3~6 帧的 N 段，≥50% 的帧被判成 N 的比例
    4. N→动作误触发率：N 段帧里被判成任意动作的比例（按类拆开）
    5. 动作→N 漏触发率：决策帧本身被判成 N 的比例
    6. 按速度分层：上面这些指标按 低/中/高 速分开看

用法：
    python tools\事件级评估.py                       # 当前档案最新模型，test 集
    python tools\事件级评估.py --run <模型目录>
    python tools\事件级评估.py --d 200 --b 67 --ln 100 --tol 2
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


def main() -> int:
    ap = argparse.ArgumentParser(description="事件级评估")
    ap.add_argument("--run", default=None, help="模型目录；不给就用当前档案 runs/ 里最新的")
    ap.add_argument("--profile", default=None, help="区域档案名；不给就用当前档案")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--d", type=float, default=None, help="反应延迟(ms)，默认取模型 meta 的 input_end_offset_ms")
    ap.add_argument("--b", type=float, default=67.0, help="责任区边界缓冲(ms)，默认 2 帧")
    ap.add_argument("--tact", type=float, default=67.0, help="动作影响长度(ms)，默认 2 帧")
    ap.add_argument("--ln", type=float, default=100.0, help="硬 N 最短长度(ms)，默认 3 帧")
    ap.add_argument("--tol", type=int, default=1,
                    help="事件匹配容差(帧)。默认 ±1（每事件评估 3 帧；调大会线性变慢）")
    ap.add_argument("--limit-events", type=int, default=300,
                    help="最多评估多少个真实动作事件（均匀抽样，默认 800；0=不限）")
    ap.add_argument("--thr", type=float, default=0.5, help="判为'出手'的置信度门槛")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pre-ms", type=float, default=200.0,
                    help="N 段两端各多少毫秒算「提前出手区」（模型本来就该在那里开始出动作）。"
                         "默认 200 = 反应延迟。这一段不计入误触发率")
    ap.add_argument("--only-sessions", default=None,
                    help="只评估这几局（逗号分隔的会话名，如 \"ZQ2\"）。"
                         "★ 对比不同模型时**必须用同一份考卷**："
                         "帧级训练按会话划分，旧的按键级训练按时间段划分，"
                         "两者默认的 test 集合不是一回事。")
    ap.add_argument("--max-n-seg", type=int, default=150, help="最多评估多少 N 段")
    ap.add_argument("--n-per-seg", type=int, default=8, help="每个 N 段最多取几帧")
    a = ap.parse_args()

    prof = a.profile or P.resolve()
    run = a.run or pick_run(quiet=True, root=(P.runs_root(prof) if prof else None))
    if not run:
        print("找不到模型目录"); return 1
    model, meta, labels, K, dev = load_model(run)
    d_ms = float(a.d if a.d is not None else (meta.get("input_end_offset_ms", 0) or 0))
    print("模型:", os.path.basename(run.rstrip("\\/")))
    print("类别:", labels, " 输入", K, "帧  d(反应延迟)=%.0fms  b=%.0fms  T_act=%.0fms  L_N_hard=%.0fms"
          % (d_ms, a.b, a.tact, a.ln))

    dirs = [d for d in sorted(glob.glob(os.path.join(P.dataset_root(prof), "*")))
            if os.path.isfile(os.path.join(d, "meta.jsonl"))]
    all_s = []
    for sd in dirs:
        all_s += D.load_session(sd)
    sp = D.split_indices(all_s, train_ratio=0.7, val_ratio=0.15, mode="time_balanced",
                         seed=42, segment_seconds=15.0)
    # ★ 用「会话名 + 样本 id」做键：load_session 每次返回的是新 dict，id() 不可靠
    test_ids = {(os.path.basename(m.get("_root") or ""), m["id"]) for m in
                (all_s[i] for i in sp[a.split])}
    if a.only_sessions:
        # ★ 指定会话 = 指定考卷。新帧级模型按会话划分训练，它的 test 局（最后一局）
        #   才是"没见过的画面"；旧模型按时间段划分，默认 test 里混着它训练过的会话。
        #   要比就两个模型都跑 --only-sessions <同一局>。
        _want = {x.strip() for x in a.only_sessions.split(",") if x.strip()}
        test_ids = {(os.path.basename(os.path.normpath(str(m.get("_root") or ""))), m["id"])
                    for m in all_s}
        test_ids = {(n, i) for (n, i) in test_ids if n in _want}
        print("只评估会话 %s：%d 个按键样本（共 %d）"
              % (sorted(_want), len(test_ids), len(all_s)))
    else:
        print("划分 %s：%d 个样本（共 %d）" % (a.split, len(test_ids), len(all_s)))

    tf = D.build_eval_transform(int(meta.get("img_size", 224)))
    speed_in = bool(meta.get("speed_input"))
    diff_in = bool(int(meta.get("diff_channels") or 0) > 0)   # 帧差通道（21 通道模型必须拼）
    gidx = {lb: i for i, lb in enumerate(labels)}

    def predict(query_idx):
        """query_idx: 时间轴下标列表 -> (pred_label_idx, conf)"""
        xs = []
        for i in query_idx:
            if i < K - 1:
                xs.append(None); continue
            frames = [TL.read_frame(tl[ii]) for ii in range(i - K + 1, i + 1)]
            # 统一用 core/dataset.build_model_input 拼通道（帧差 + 速度），
            # 和训练 / 部署逐字一致，别再手搓 torch.cat
            x = D.build_model_input(tf(D.to_video_tensor(np.stack(frames))),
                                    use_diff=diff_in, use_speed=speed_in,
                                    speed_px_s=tl[i].speed)
            xs.append(x)
        out = [None] * len(query_idx)
        ok = [(j, x) for j, x in enumerate(xs) if x is not None]
        for s in range(0, len(ok), a.batch):
            chunk = ok[s:s + a.batch]
            xb = torch.stack([c[1] for c in chunk]).to(dev)
            with torch.no_grad():
                p = F.softmax(model(xb).float(), 1).cpu().numpy()
            for (j, _x), row in zip(chunk, p):
                out[j] = (int(row.argmax()), float(row.max()), row)
        return out

    # ---------------- 逐会话：建时间轴 + 帧级标签 + 评估 ----------------
    ev_total = {lb: dict(n=0, hit=0, missN=0) for lb in ACTION}
    delays = []
    n_frames_all = 0
    n_mid = dict(n=0, false=0)      # N 段中间（真正的"该不动"区域）
    n_edge = dict(n=0, false=0)     # N 段两端（提前出手区，不计入误触发率）
    n_false = {lb: 0 for lb in ACTION}
    short_n = dict(n=0, hit=0)
    speed_rows = []          # (speed, hit?)

    for sd in dirs:
        name = os.path.basename(sd)
        tl = TL.build_timeline([sd])[name]
        if not tl:
            continue
        ev = TL.events_of(sd)
        lab = TL.assign_frame_labels(tl, ev, 30.0, d_ms, a.b, a.tact, a.ln)
        ts = np.array([f.t for f in tl])

        # 只看本 split 里的事件
        my_ev = [m for m in ev if (name, m["id"]) in test_ids and m["label"] in ACTION]
        if not my_ev:
            continue
        if a.limit_events and len(my_ev) > a.limit_events:
            step = len(my_ev) / a.limit_events
            my_ev = [my_ev[int(k * step)] for k in range(a.limit_events)]

        # ① 决策帧 + ② 触发延迟（在决策帧 ±tol 周围扫）
        q = []
        meta_q = []
        tol_s = a.tol / 30.0
        for m in my_ev:
            c = float(m["t_anchor"]) - d_ms / 1000.0
            i0 = int(np.searchsorted(ts, c - tol_s, "left"))
            i1 = int(np.searchsorted(ts, c + tol_s, "right"))
            for i in range(i0, i1):
                q.append(i); meta_q.append(m)
        import time as _t
        _t0 = _t.time()
        print("  [%s] 时间轴 %d 帧，本集事件 %d 个…" % (name, len(tl), len(my_ev)), flush=True)
        res = predict(q) if q else []
        print("      决策帧 %d 个 -> 用时 %.0fs" % (len(q), _t.time() - _t0), flush=True)
        # 一个事件在容差范围内可能被好几帧命中 —— 按**事件**统计一次
        hit_ev = set()
        for (_i, m, r) in zip(q, meta_q, res):
            if r is None:
                continue
            pi, conf, _ = r
            if labels[pi] == m["label"] and conf >= a.thr:
                hit_ev.add(m["id"])
        # 注意：这里只能**累加**，不能清零 —— 会话之间 ev_total 是共用的
        for m in my_ev:
            ev_total[m["label"]]["n"] += 1
            if m["id"] in hit_ev:
                ev_total[m["label"]]["hit"] += 1
            speed_rows.append((float(m.get("speed_px_s") or 0.0), m["id"] in hit_ev))

        # ③ N 段：短 N 召回 + 误触发率
        i = 0
        segs = []
        while i < len(tl):
            if lab[i] == "N":
                j = i
                while j + 1 < len(tl) and lab[j + 1] == "N":
                    j += 1
                segs.append((i, j))
                i = j + 1
            else:
                i += 1
        if len(segs) > a.max_n_seg:
            step = len(segs) / a.max_n_seg
            segs = [segs[int(k * step)] for k in range(a.max_n_seg)]
        qn, seg_id = [], []
        for si, (i0, i1) in enumerate(segs):
            n = i1 - i0 + 1
            pick = np.linspace(i0, i1, min(n, a.n_per_seg)).astype(int) if n > a.n_per_seg else range(i0, i1 + 1)
            for k in pick:
                qn.append(int(k)); seg_id.append((si, n))
        _t0 = _t.time()
        rn = predict(qn) if qn else []
        print("      N 段 %d 个 / %d 帧 -> 用时 %.0fs" % (len(segs), len(qn), _t.time() - _t0), flush=True)
        pre_s = a.pre_ms / 1000.0
        seg_hit = {}
        for (k, (si, n), r) in zip(qn, seg_id, rn):
            if r is None:
                continue
            pi, conf, _ = r
            lb = labels[pi]
            i0, i1 = segs[si]
            # 距离本段任一端小于 pre_ms 的帧算"提前出手区"，不计入误触发率
            edge = (ts[min(i1 + 1, len(ts) - 1)] - ts[k] < pre_s) or                    (ts[k] - ts[max(i0 - 1, 0)] < pre_s)
            n_frames_all += 1
            (n_edge if edge else n_mid)["n"] += 1
            # ★ 2026-11-11（用户："效果这么差"）—— 这里原来只看 argmax，**没看置信度**，
            #   于是"argmax 恰好是某个动作、但分数只有 0.3"的帧也被算成误触发，
            #   读数能虚高好几倍（部署端 6_自动玩.py 根本不会按下去）。
            #   现在的判据和部署端一致：argmax 是动作类 **且** conf >= --thr 才算"真会按"。
            pressed = (lb != "N") and (conf >= a.thr)
            if pressed:
                (n_edge if edge else n_mid)["false"] += 1
                if lb in n_false:
                    n_false[lb] += 1
            seg_hit.setdefault(si, []).append(0 if pressed else 1)
        for si, hits in seg_hit.items():
            n = segs[si][1] - segs[si][0] + 1
            if 3 <= n <= 6:            # 短 N（3~6 帧 = 100~200ms）
                short_n["n"] += 1
                if sum(hits) >= 0.5 * len(hits):
                    short_n["hit"] += 1
        TL._FRAME_CACHE.clear()

    # ---------------- 报告 ----------------
    tot_n = sum(v["n"] for v in ev_total.values())
    tot_hit = sum(v["hit"] for v in ev_total.values())
    print()
    print("=" * 74)
    print("事件级评估（%s 集，%d 个真实动作事件）" % (a.split, tot_n))
    print("=" * 74)
    print("  类别   事件数   召回    漏判")
    for lb in ACTION:
        v = ev_total[lb]
        if v["n"] == 0:
            continue
        r = v["hit"] / v["n"]
        print("  %-5s %6d  %5.1f%%  %5.1f%%" % (lb, v["n"], 100 * r, 100 * (1 - r)))
    if tot_n:
        print("  %-5s %6d  %5.1f%%  %5.1f%%" % ("总", tot_n, 100 * tot_hit / tot_n, 100 * (1 - tot_hit / tot_n)))
    print()
    if n_frames_all:
        print("N 段评估：共 %d 帧（段中间 %d / 段两端 %d）"
              % (n_frames_all, n_mid["n"], n_edge["n"]))
        print("  （判据：argmax 是动作类 且 conf >= %.2f，即部署端真会按下去；"
              "段中间才是硬要求）" % a.thr)
        print("  N→动作 误触发率（整体）：%5.1f%%" % (100.0 * sum(n_false.values()) / n_frames_all))
        if n_mid["n"]:
            print("  N→动作 误触发率（**段中间**，真正该不动的区域）：%5.1f%%"
                  % (100.0 * n_mid["false"] / n_mid["n"]))
        if n_edge["n"]:
            print("      段两端（提前出手区，只作参考）：%5.1f%%" % (100.0 * n_edge["false"] / n_edge["n"]))
        for lb in ACTION:
            if n_false[lb]:
                print("      %-3s %5.0f 帧  %4.1f%%" % (lb, n_false[lb], 100.0 * n_false[lb] / n_frames_all))
        if short_n["n"]:
            print("  短 N（3~6 帧）召回：%d/%d = %.1f%%"
                  % (short_n["hit"], short_n["n"], 100.0 * short_n["hit"] / short_n["n"]))
    if speed_rows:
        sp_arr = np.array([s for s, _ in speed_rows])
        hit_arr = np.array([h for _, h in speed_rows])
        q1, q2 = np.percentile(sp_arr, [33, 66])
        print()
        print("按速度分档的事件召回：")
        for nm, lo, hi in (("低速", -1, q1), ("中速", q1, q2), ("高速", q2, 1e9)):
            m = (sp_arr > lo) & (sp_arr <= hi)
            if m.sum():
                print("  %s(%3.0f~%3.0f px/s)  %4d 个事件  召回 %5.1f%%"
                      % (nm, max(lo, 0), min(hi, 999), m.sum(), 100.0 * hit_arr[m].mean()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
