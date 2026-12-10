# -*- coding: utf-8 -*-
"""两个模型的输出融合评估（不需要重新训练）。

为什么会有这个东西：帧级训练的两版各有偏科 ——
  v1（138 轮，短 N 占 83% 名额）：召回还行 85.7%，但「该不动却按」24.3%；
  v2（31 轮，动作前/动作后 N 平衡）：误触发降到 11.4%，召回掉到 78.2%。
两版的错误方向正好相反，先看看把它们的概率**平均**一下能不能两头都占。
这是零训练成本的尝试：如果有效，就不用再烧几小时重训。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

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


def probs_at(model, meta, tl, idxs, K, tf, dev, batch=64):
    speed_in = bool(meta.get("speed_input"))
    diff_in = bool(int(meta.get("diff_channels") or 0) > 0)
    out = [None] * len(idxs)
    for s in range(0, len(idxs), batch):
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
            out[j] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="两模型概率融合评估")
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--session", default="ZQ2")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--thr", type=float, default=0.85)
    ap.add_argument("--weights", default="0,0.25,0.5,0.75,1",
                    help="B 的权重（0=全用 A，1=全用 B）")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    prof = a.profile or P.resolve()
    sd = os.path.join(P.dataset_root(prof), a.session)
    ma, meta_a, lab_a, Ka, imga, da = load_model(a.run_a, dev)
    mb, meta_b, lab_b, Kb, imgb, db = load_model(a.run_b, dev)
    assert lab_a == lab_b and Ka == Kb, "两个模型的类别/帧数必须一致才能融合"
    labels = lab_a
    K, img, d = Ka, imga, da
    print('A:', os.path.basename(a.run_a.rstrip(chr(92)+chr(47))),
          ' B:', os.path.basename(a.run_b.rstrip(chr(92)+chr(47))))
    tf = D.build_eval_transform(img)
    tl = TL.build_timeline([sd])[a.session]
    ev = TL.events_of(sd)
    lab = TL.assign_frame_labels(tl, ev, 30.0, d, 67.0, 67.0, 100.0)
    ts = np.array([f.t for f in tl])
    n_idx = {lb: i for i, lb in enumerate(labels)}

    # 四组探针帧（和 N误触发诊断.py 完全一致）
    act_idx, act_lb = [], []
    for m in ev:
        if str(m["label"]) not in n_idx or str(m["label"]) == "N":
            continue
        c = float(m["t_anchor"]) - d / 1000.0
        i = int(np.searchsorted(ts, c, "left"))
        if 0 <= i < len(tl):
            act_idx.append(i); act_lb.append(str(m['label']))
    clean_idx = []
    for m in ev:
        t0 = float(m["t_anchor"])
        for off in (250, 300, 350):
            i = int(np.searchsorted(ts, t0 + off / 1000.0, 'left'))
            if 0 <= i < len(tl) and lab[i] == "N":
                clean_idx.append(i)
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

    groups = [('动作决策帧(该按)', act_idx), ('干净N(动画中)', clean_idx),
              ('长N 段中间', mid_long), ('短N(3~6帧)', short_frames)]
    cache = {}
    for nm, idxs in groups:
        if not idxs:
            continue
        cache[nm] = (probs_at(ma, meta_a, tl, idxs, K, tf, dev),
                     probs_at(mb, meta_b, tl, idxs, K, tf, dev))

    ws = [float(x) for x in a.weights.split(',') if x.strip() != '']
    print()
    print("thr=%.2f   列 = B 的权重（0=全用 A）" % a.thr)
    print("%-18s" % "探针" + "".join("%9.2f" % w for w in ws))
    for nm, idxs in groups:
        if nm not in cache:
            continue
        row = []
        for w in ws:
            pa, pb = cache[nm]
            good = 0; tot = 0
            for r_a, r_b, lb in zip(pa, pb, (act_lb if nm.startswith('动作') else [None]*len(idxs))):
                if r_a is None or r_b is None:
                    continue
                p = w * r_b + (1 - w) * r_a
                pi = int(p.argmax()); conf = float(p[pi])
                if nm.startswith('动作'):
                    good += int(labels[pi] == lb and conf >= a.thr)
                else:
                    good += int(labels[pi] != 'N' and conf >= a.thr)   # 误触发
                tot += 1
            row.append(100.0 * good / max(1, tot))
        print("%-18s" % nm + "".join("%8.1f%%" % v for v in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())