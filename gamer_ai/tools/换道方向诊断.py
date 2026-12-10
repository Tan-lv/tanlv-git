# -*- coding: utf-8 -*-
"""换道方向诊断：模型是不是"按上一次的方向再按一次"？

背景（用户 2026-11-14）："本应该按 A 却按 D，本应该按 D 却按 A"。
   方向类错误有两种完全不同的成因：
     ① 真的把左右看反了（镜像 / 键位 / 取景问题）—— 那不管上一次按了什么，都会反；
     ② **因果混淆**：模型学的是"画面已经往左偏了 → 再按左"，而不是
        "左边有障碍 → 往右"。这种错只在**连续换道、且方向相反**时出现：
        上一次按 A（画面左偏），这次该按 D，但模型看到画面还在左偏 -> 又按 A。
   这个脚本把这两种情况分开数：按 (上一次动作, 本次正确动作) 分组看预测分布。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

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

OPP = {"A": "D", "D": "A"}


def load_model(run_dir, dev):
    meta = json.load(open(os.path.join(run_dir, "model_meta.json"), encoding="utf-8"))
    labels = list(meta["labels"])
    K = int(meta["in_frames"])
    img = int(meta.get("img_size", 224))
    d = float(meta.get("input_end_offset_ms", 0) or 0)
    model = build_model(K, len(labels), pretrained=False,
                        in_channels=meta.get("in_channels"))
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck))
    model.to(dev).eval()
    return model, meta, labels, K, img, d


def main() -> int:
    ap = argparse.ArgumentParser(description="换道方向诊断")
    ap.add_argument("--run", required=True)
    ap.add_argument("--session", default="ZQ2")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--thr", type=float, default=0.85)
    a = ap.parse_args()

    prof = a.profile or P.resolve()
    sd = os.path.join(P.dataset_root(prof), a.session)
    if not os.path.isdir(sd):
        print("没有这个会话:", sd)
        return 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta, labels, K, img, d = load_model(a.run, dev)
    print("模型:", os.path.basename(a.run.rstrip("\\/")), " 类别:", labels)
    tf = D.build_eval_transform(img)
    speed_in = bool(meta.get("speed_input"))
    diff_in = bool(int(meta.get("diff_channels") or 0) > 0)
    tl = TL.build_timeline([sd])[a.session]
    ev = TL.events_of(sd)
    ts = np.array([f.t for f in tl])

    # 只取方向类事件（A/D），带上"上一次动作"
    rows = []
    prev = None
    for m in ev:
        lb = str(m["label"])
        if lb in ("A", "D"):
            rows.append((m, prev))
        prev = lb if lb in ("A", "D", "S", "W") else prev

    idxs, meta_rows = [], []
    for m, pv in rows:
        c = float(m["t_anchor"]) - d / 1000.0
        i = int(np.searchsorted(ts, c, "left"))
        if 0 <= i < len(tl):
            idxs.append(i)
            meta_rows.append((str(m["label"]), pv))

    preds = []
    for s in range(0, len(idxs), 64):
        chunk = [(s + j, i) for j, i in enumerate(idxs[s:s + 64]) if i >= K - 1]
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
            preds.append((int(row.argmax()), float(row.max())))

    got = [None] * len(idxs)
    for (s_j, _), pr in zip([(s + j, i) for s in range(0, len(idxs), 64)
                             for j, i in enumerate(idxs[s:s + 64]) if i >= K - 1], preds):
        got[s_j] = pr

    tot = Counter()
    by_group = defaultdict(Counter)
    for g, (true_lb, pv) in zip(got, meta_rows):
        if g is None:
            continue
        pl, conf = labels[g[0]], g[1]
        pressed = pl if (pl != "N" and conf >= a.thr) else "N"
        if pressed == true_lb:
            kind = "对"
        elif pressed == "N":
            kind = "漏(没按)"
        elif pressed == OPP.get(true_lb):
            kind = "按反了"
        elif pv is not None and pressed == pv:
            kind = "重复上一次方向"
        else:
            kind = "按了别的"
        tot[kind] += 1
        by_group[(pv or "-", true_lb)][kind] += 1

    n = sum(tot.values())
    print()
    print("方向类事件 %d 个（阈值 %.2f）" % (n, a.thr))
    for k, v in tot.most_common():
        print("  %-12s %5d  %5.1f%%" % (k, v, 100.0 * v / max(1, n)))
    print()
    print("按「上一次动作 → 本次正确动作」拆开看：")
    print("  %-14s %5s  %s" % ("(上一次,本次)", "个数", "分布"))
    for key in sorted(by_group, key=lambda x: -sum(by_group[x].values())):
        c = by_group[key]
        m = sum(c.values())
        dist = " ".join("%s %d" % (k, v) for k, v in c.most_common())
        print("  %-14s %5d  %s" % ("%s→%s" % key, m, dist))
    return 0


if __name__ == "__main__":
    sys.exit(main())
