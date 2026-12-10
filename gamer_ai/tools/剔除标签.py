# -*- coding: utf-8 -*-
"""从数据集里剔除某个标签（默认把 Q 拿掉）。

背景（用户 2026-11-11）：
    Q 只有 83 个样本（帧级训练里只有 57 个），模型根本学不准 —— 实测
    precision 0.185 / recall 0.833，而且它在抢 D 的概率质量（D 的样本有 6 个
    被判成了 Q），把 D 的召回从 91.6% 拖到 60~72%。既然不打算再采 Q，就把它
    整类清掉，让 6 类（A/D/S/W/G/N）干净一点。

★ 安全第一：默认不是"删"，而是**移到隔离区**（--mode quarantine）：
      gamer_ai\\dataset_removed\\<标签>_<时间戳>\\<会话名>\\...
    并且每个 meta.jsonl 先备份成 meta.jsonl.bak_<时间戳> 再重写。
    → 训练/评估立刻看不到这些样本了，但数据还在磁盘上，随时能还原。
    确认真的不要了，再加 --mode delete 真删，或者自己把隔离目录删掉。

用法：
    python tools\\剔除标签.py --labels Q                 :: 预览（不动任何文件）
    python tools\\剔除标签.py --labels Q --apply         :: 真的移动到隔离区
    python tools\\剔除标签.py --labels Q,Q2 --apply --mode delete
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from core import profiles as P


def session_dirs(prof):
    ds = P.dataset_root(prof)
    return [d for d in sorted(glob.glob(os.path.join(ds, "*")))
            if os.path.isfile(os.path.join(d, "meta.jsonl"))]


def main() -> int:
    ap = argparse.ArgumentParser(description="从数据集里剔除指定标签")
    ap.add_argument("--labels", required=True, help="要剔除的标签，逗号分隔，例如 Q")
    ap.add_argument("--profile", default=None, help="区域档案；不给就用当前档案")
    ap.add_argument("--apply", action="store_true", help="真的执行（不给就是预览）")
    ap.add_argument("--mode", choices=["quarantine", "delete"], default="quarantine",
                    help="quarantine=移到隔离目录（默认，可还原）；delete=真删")
    a = ap.parse_args()

    bad = {x.strip().upper() for x in a.labels.split(",") if x.strip()}
    prof = a.profile or P.resolve()
    dirs = session_dirs(prof)
    if not dirs:
        print("没有会话")
        return 1
    stamp = time.strftime("%Y%m%d_%H%M%S")
    qroot = os.path.join(HERE, "dataset_removed", "%s_%s" % ("_".join(sorted(bad)), stamp))
    print("档案：%s" % prof)
    print("要剔除的标签：%s" % sorted(bad))
    print("模式：%s%s" % ("移到隔离区 " + qroot if a.mode == "quarantine" else "**真删**",
                        "" if a.apply else "（预览，不改动任何文件）"))
    print("")

    tot_drop = tot_keep = 0
    for sd in dirs:
        name = os.path.basename(sd)
        mf = os.path.join(sd, "meta.jsonl")
        keep, drop = [], []
        with open(mf, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    m = json.loads(line)
                except Exception:
                    continue
                (drop if str(m.get("label", "")).upper() in bad else keep).append((line, m))
        if not drop:
            print("  %-22s 没有要剔除的样本（%d 条）" % (name, len(keep)))
            continue
        cnt = {}
        for _, m in drop:
            lb = str(m.get("label"))
            cnt[lb] = cnt.get(lb, 0) + 1
        print("  %-22s 保留 %5d / 剔除 %4d  %s" % (name, len(keep), len(drop), cnt))
        tot_drop += len(drop)
        tot_keep += len(keep)
        if not a.apply:
            continue

        # 1) 先备份 meta.jsonl（只备份一次，避免重复跑时把备份覆盖成"已剔除"版本）
        bak = os.path.join(sd, "meta.jsonl.bak_%s" % stamp)
        if not os.path.exists(bak):
            shutil.copy2(mf, bak)
        # 2) 处理样本文件（移到隔离区 / 删除）
        for _, m in drop:
            rel = str(m.get("file") or "").replace("/", os.sep).replace("\\", os.sep)
            if not rel:
                continue
            src = os.path.join(sd, rel)
            if not os.path.isfile(src):
                continue
            if a.mode == "delete":
                os.remove(src)
            else:
                dst = os.path.join(qroot, name, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                # 隔离区里重名就加序号，别互相覆盖
                if os.path.exists(dst):
                    stem, ext = os.path.splitext(dst)
                    k = 1
                    while os.path.exists("%s_%d%s" % (stem, k, ext)):
                        k += 1
                    dst = "%s_%d%s" % (stem, k, ext)
                shutil.move(src, dst)
        # 3) 重写 meta.jsonl（只留没被剔除的行，顺序不变）
        with open(mf, "w", encoding="utf-8", newline="\n") as f:
            for line, _ in keep:
                f.write(line + "\n")

    print("")
    print("合计：保留 %d 条，剔除 %d 条" % (tot_keep, tot_drop))
    if not a.apply:
        print("这是预览。确认无误就加 --apply 真的执行。")
    elif a.mode == "quarantine":
        print("数据已移到隔离区：%s" % qroot)
        print("想还原：把里面的文件搬回原会话目录，并用 meta.jsonl.bak_* 覆盖 meta.jsonl。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
