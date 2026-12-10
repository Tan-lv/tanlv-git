# -*- coding: utf-8 -*-
r"""预览帧级采样：条目数、类别比例、短 N 覆盖、窗口完整性检查。

用法：
    python tools\预览采样.py
    python tools\预览采样.py --profile <档案名> --n-ratio 1.0
"""
from __future__ import annotations

import argparse
import glob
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

from core import profiles as P
from core import sampler as S
from core import timeline as TL
from core.config import Config


def main() -> int:
    ap = argparse.ArgumentParser(description="预览帧级采样")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--n-ratio", type=float, default=1.0, help="N 总量上上限 = 正样本 × 这个值")
    ap.add_argument("--n-max-per-seg", type=int, default=6, help="长 N 段最多采几帧")
    ap.add_argument("--n-approach", type=int, default=4, help="每个事件前采几帧「障碍还远」N")
    ap.add_argument("--approach-fore", type=float, default=600.0,
                    help="「障碍还远」往回看多远（毫秒）")
    ap.add_argument("--d", type=float, default=200.0, help="反应延迟(ms)")
    ap.add_argument("--ln", type=float, default=100.0, help="硬 N 最短长度(ms)")
    a = ap.parse_args()

    prof = a.profile or P.resolve()
    dirs = [d for d in sorted(glob.glob(os.path.join(P.dataset_root(prof), "*")))
            if os.path.isfile(os.path.join(d, "meta.jsonl"))]
    if not dirs:
        print("没有会话"); return 1
    print("档案:", prof, " 会话:", len(dirs))

    # 帧级模式按会话划分（避免同局时间重叠造成的泄漏）
    names = [os.path.basename(d) for d in dirs]
    n = len(names)
    if n >= 3:
        test_s = {names[-1]}
        val_s = {names[-2]}
        train_s = set(names[:-2])
    else:
        train_s, val_s, test_s = set(names), set(), set()
    print("划分（按会话）：train %d / val %d / test %d" % (len(train_s), len(val_s), len(test_s)))

    cfg = Config()
    for tag, ss in (("train", train_s), ("val", val_s), ("test", test_s)):
        if not ss:
            continue
        tls, items = S.plan_items(dirs, d_ms=a.d, l_n_hard_ms=a.ln,
                                  n_ratio=a.n_ratio, n_max_per_seg=a.n_max_per_seg,
                                  n_approach=a.n_approach,
                                  approach_fore_ms=a.approach_fore,
                                  split=tuple(ss))
        st = S.plan_stats(items)
        print()
        print("=== %s：%d 个条目 ===" % (tag, st["n"]))
        print("  类别:", st["labels"])
        print("  来源: " + " / ".join("%s %d" % (S.KIND_NAMES[k], st["kinds"].get(k, 0))
                                     for k in S.KIND_NAMES))

    # 完整性检查（用 train 的前若干个条目）
    tls, items = S.plan_items(dirs, d_ms=a.d, l_n_hard_ms=a.ln, n_ratio=a.n_ratio,
                              n_max_per_seg=a.n_max_per_seg, split=tuple(train_s))
    ds_plain = S.FrameDataset(tls, items, list("ADGNQSW"), cfg, 224, 6, 1, None, False, True)
    ds_diff = S.FrameDataset(tls, items, list("ADGNQSW"), cfg, 224, 6, 1, None, True, True)
    print()
    print("=== 窗口检查 ===")
    for name, ds in (("无帧差", ds_plain), ("含帧差", ds_diff)):
        x, y = ds[0]
        print("  %s：张量 %s  标签 %s" % (name, tuple(x.shape), ds.labels[y]))
    # 抽 5 个动作条目核对"查询帧的帧级标签 == 条目标签"
    ok = 0
    chk = [it for it in items if it.kind == "action"][:5]
    for it in chk:
        tl = tls[it.sess]
        if tl[it.q].label == it.label:
            ok += 1
    print("  动作条目的查询帧标签一致：%d/%d" % (ok, len(chk)))
    # 每一类 N 的实际条数（哪一类被挤死了，一眼就能看出来）
    from collections import Counter
    _c = Counter(it.kind for it in items)
    print("  各来源条数: " + " / ".join("%s %d" % (S.KIND_NAMES[k], _c.get(k, 0))
                                     for k in S.KIND_NAMES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
