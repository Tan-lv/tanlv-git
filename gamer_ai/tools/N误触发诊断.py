# -*- coding: utf-8 -*-
"""N 误触发诊断：把"该不动"的帧分成几类，看模型到底在哪一类上崩。

为什么要分：帧级标注把**所有**非动作区的帧都标成 N，其中包含两类性质完全不同的帧：
  · 干净 N：按键之后的换道动画（人已经在动画里，明确不该再按）；
  · 长 N 段中间：一段长时间没按键，可能只是「人在等更近」或「这一步打算跳/滚」，
    画面上有障碍，但人的选择是别的动作 —— 这类帧标 N 本身就是标签噪声。
事件级评估只报一个总的误触发率，看不出是哪一类。这个脚本把两类拆开数。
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

from core import dataset as D
from core import profiles as P
from core import timeline as TL
from core.model import build_model


def load_model(run_dir):
    meta = json.load(open(os.path.join(run_dir, "model_meta.json"), encoding="utf-8"))
    labels = list(meta["labels"])
    K = int(meta["in_frames"])
    img = int(meta.get("img_size", 224))
    d = float(meta.get("input_end_offset_ms", 0) or 0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(K, len(labels), pretrained=False,
                        in_channels=meta.get("in_channels"))
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck))
    model.to(dev).eval()
    return model, meta, labels, K, img, d, dev


def predict_at(model, tl, idxs, K, tf, meta, dev, batch=64):
    """在给定时间轴下标上推理，返回 [(argmax_label_idx, conf), ...]"""
    speed_in = bool(meta.get("speed_input"))
    diff_in = bool(int(meta.get("diff_channels") or 0) > 0)
    out = [None] * len(idxs)
    for s in range(0, len(idxs), batch):
        # ★ 下标必须是**全局**的（s + j），否则每批都写回 out[0..batch)，
        #   最后只有最后一批留在结果里（踩过：读出来的样本数永远是 64）
        chunk = [(s + j, i) for j, i in enumerate(idxs[s:s + batch]) if i >= K - 1]
        if not chunk:
            continue
        xs = []
        for _, i in chunk:
            frames = [TL.read_frame(tl[ii]) for ii in range(i - K + 1, i + 1)]
            xs.append(D.build_model_input(tf(D.to_video_tensor(np.stack(frames))),
                                          use_diff=diff_in, use_speed=speed_in,
                                          speed_px_s=tl[i].speed))
        with torch.no_grad():
            p = torch.softmax(model(torch.stack(xs).to(dev)).float(), 1).cpu().numpy()
        for (j, _), row in zip(chunk, p):
            out[j] = (int(row.argmax()), float(row.max()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="N 误触发分类诊断")
    ap.add_argument("--run", required=True, help="模型目录")
    ap.add_argument("--session", default="ZQ2", help="评估哪一局")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--thr", type=float, default=0.85, help="部署阈值")
    a = ap.parse_args()

    prof = a.profile or P.resolve()
    sd = os.path.join(P.dataset_root(prof), a.session)
    if not os.path.isdir(sd):
        print("没有这个会话:", sd); return 1
    model, meta, labels, K, img, d, dev = load_model(a.run)
    print('模型:', os.path.basename(a.run.rstrip(chr(92)+chr(47))))
    tf = D.build_eval_transform(img)
    tl = TL.build_timeline([sd])[a.session]
    ev = TL.events_of(sd)
    lab = TL.assign_frame_labels(tl, ev, 30.0, d, 67.0, 67.0, 100.0)
    ts = np.array([f.t for f in tl])
    n_idx = {lb: i for i, lb in enumerate(labels)}

    # --- A) 真实动作决策帧 ---
    act_idx, act_lb = [], []
    for m in ev:
        if str(m["label"]) not in n_idx or str(m["label"]) == "N":
            continue
        c = float(m["t_anchor"]) - d / 1000.0
        i = int(np.searchsorted(ts, c, "left"))
        if 0 <= i < len(tl):
            act_idx.append(i); act_lb.append(str(m['label']))

    # --- B) 干净 N：每次按键后 +250 / +300 / +350ms 的帧（换道动画中）---
    clean_idx = []
    for m in ev:
        t0 = float(m["t_anchor"])
        for off in (250, 300, 350):
            i = int(np.searchsorted(ts, t0 + off / 1000.0, 'left'))
            if 0 <= i < len(tl) and lab[i] == "N":
                clean_idx.append(i)

    # --- C/D) N 段：按长度分成 短(3~6) / 中 / 长(>=14)，再分 段中间 / 段两端 ---
    mid_long, edge_long, short_frames = [], [], []
    i = 0
    while i < len(tl):
        if lab[i] != "N":
            i += 1; continue
        j = i
        while j + 1 < len(tl) and lab[j + 1] == "N":
            j += 1
        n = j - i + 1
        if 3 <= n <= 6:
            short_frames += list(range(i, j + 1))
        elif n >= 14:
            for k in range(i, j + 1):
                edge = (ts[min(j + 1, len(ts) - 1)] - ts[k] < 0.2) or (ts[k] - ts[max(i - 1, 0)] < 0.2)
                (edge_long if edge else mid_long).append(k)
        i = j + 1

    def rate(idxs, title):
        if not idxs:
            print("  %-24s （没有帧）" % title); return
        res = predict_at(model, tl, idxs, K, tf, meta, dev)
        got = [r for r in res if r is not None]
        pressed = [r for r in got if labels[r[0]] != 'N' and r[1] >= a.thr]
        act = {}
        for r in pressed:
            lb = labels[r[0]]
            act[lb] = act.get(lb, 0) + 1
        dist = " ".join("%s:%d" % (k, v) for k, v in sorted(act.items())) or "-"
        print('  %-24s %5d 帧  会按下 %5.1f%%   %s'
              % (title + (' 段中间' if '长N' in title else ''), len(got),
                 100.0 * len(pressed) / max(1, len(got)), dist))

    print()
    print("== 动作决策帧（应该按下） ==")
    res = predict_at(model, tl, act_idx, K, tf, meta, dev)
    hit = 0
    for r, lb in zip(res, act_lb):
        if r is not None and labels[r[0]] == lb and r[1] >= a.thr:
            hit += 1
    print("  %d 个事件，召回 %.1f%%" % (len(act_lb), 100.0 * hit / max(1, len(act_lb))))
    print()
    print("== 该不动（不应该按下） ==")
    rate(clean_idx, "干净N(按键后250~350ms)")
    rate(mid_long, "长N(>=14帧)")
    rate(edge_long, "长N 段两端")
    rate(short_frames, "短N(3~6帧)")
    return 0


if __name__ == "__main__":
    sys.exit(main())