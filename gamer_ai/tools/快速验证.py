# -*- coding: utf-8 -*-
"""快速验证：用小份数据 + 少轮数跑一遍，几分钟内看"这个改动有没有用"。

为什么需要它（用户 2026-11-11）：
    一版训练要 3~5 小时，改一个采样参数就要等一晚，根本没法迭代。
    这个脚本把流程压成一条命令：
        抽 1/k 的按键 -> 练几轮 -> 立刻在**固定的考卷**上打分 -> 记进 scoreboard.csv
    20 分钟内出结论。只有通过验证的方案，才值得拿去跑全量训练。

★ 设计上的三条硬规矩（不遵守的话快测就是自欺欺人）：
  ① 考卷固定：永远用按会话划分的最后一局（默认 ZQ2），绝不参与训练。
  ② 组成比例不变：只按 k 抽按键，动作/短N/动作前N/动作后N/长N 一起等比缩水，
     所以快测和全量的"题目类型比例"一样，差异只在数据量和轮数。
  ③ 判据是部署口径：事件召回 + N→动作误触发（argmax 是动作类且 conf>=阈值），
     不是帧级 macro-F1 —— 实测 macro-F1 0.76 的模型照样在空旷段乱按。

用法：
    python tools\快速验证.py --tag 基线 --epochs 10 --event-stride 3
    python tools\快速验证.py --tag 短N20 -- --frame-n-short-share 0.20
    python tools\快速验证.py --list          :: 看历史成绩表
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import subprocess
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

BOARD = os.path.join(HERE, "runs", "_screen", "scoreboard.csv")


def session_dirs(prof):
    ds = P.dataset_root(prof)
    return [d for d in sorted(glob.glob(os.path.join(ds, "*")))
            if os.path.isfile(os.path.join(d, "meta.jsonl"))]


def run_eval(run_dir, sess, thr):
    """跑事件级评估，把三个关键数抠出来。返回 dict 或 None。"""
    script = os.path.join(HERE, "tools", "事件级评估.py")
    cmd = [sys.executable, script, "--run", run_dir,
           "--only-sessions", sess, "--thr", str(thr)]
    out = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout or ""
    rec = {}
    m = re.search(r"^\s+总\s+\d+\s+([\d.]+)%", out, re.M)
    if m:
        rec["recall"] = float(m.group(1))
    m = re.search(r"段中间.*?：\s*([\d.]+)%", out)
    if m:
        rec["n_mid"] = float(m.group(1))
    m = re.search(r"短 N（3~6 帧）召回：\d+/\d+ = ([\d.]+)%", out)
    if m:
        rec["shortN"] = float(m.group(1))
    # 每类召回（用户 2026-11-11 特别关心 D：去掉 Q 就是想让 D 不再被抢概率）
    #   只认「事件级评估」那张表里的行（缩进 2 个空格 + 单字母 + 事件数 + 召回%），
    #   N 段那张表的行是 6 个空格缩进，不会误配。
    #   用 split 而不是正则：正则里的反斜杠在不同层嵌套（PowerShell / 编辑器 / 本文件）
    #   很容易被吃掉一层，变成"s+d+"这种永远匹配不上的东西（踩过）。
    rec["per_class"] = {}
    for line in out.splitlines():
        parts = line.split()
        if (len(parts) == 4 and len(parts[0]) == 1 and parts[0].isupper()
                and line.startswith("  ") and not line.startswith("   ")):
            try:
                rec["per_class"][parts[0]] = float(parts[2].rstrip("%"))
            except Exception:
                pass
    if len(rec) < 3:
        print(out[-1500:])
        return None
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="快速验证（小份数据 + 少轮数）")
    ap.add_argument("--profile", default=None, help="区域档案；不给就用当前档案")
    ap.add_argument("--tag", default="", help="这次实验的名字（写进成绩表）")
    ap.add_argument("--epochs", type=int, default=10, help="练几轮（默认 10）")
    ap.add_argument("--event-stride", type=int, default=3,
                    help="每 k 个按键取 1 个（默认 3 = 只用 1/3 数据）")
    ap.add_argument("--thr", type=float, default=0.85, help="部署阈值（默认 0.85）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-train", action="store_true", help="不训练，只对已有目录打分")
    ap.add_argument("--run", default=None, help="配合 --no-train：对哪个目录打分")
    ap.add_argument("--list", action="store_true", help="只打印历史成绩表")
    a, extra = ap.parse_known_args()
    # ★ parse_known_args 会把我们用来分界的 "--" 也留下来，原样转发给 trainer 就会
    #   "unrecognized arguments: --"，所以这里要剔掉。剩下的都当 trainer 参数转发。
    extra = [x for x in extra if x != "--"]

    if a.list:
        if not os.path.isfile(BOARD):
            print("还没有成绩，先跑一次：python tools\\快速验证.py --tag 试一下")
            return 0
        with open(BOARD, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        print("%-16s %6s %6s %6s %6s %6s" % tuple(rows[0]))
        for r in rows[1:]:
            print("%-16s %6s %6s %6s %6s %6s" % tuple(r))
        return 0

    prof = a.profile or P.resolve()
    dirs = session_dirs(prof)
    if not dirs:
        print("没有会话")
        return 1
    names = [os.path.basename(d) for d in dirs]
    # ★ 考卷固定：按会话划分，最后一局当 test（和 trainer 的划分规则一致）
    test_s = names[-1]

    if not a.no_train:
        stamp = time.strftime("%m%d_%H%M")
        tag = a.tag or ("screen_" + stamp)
        out = os.path.join(HERE, "runs", "_screen", "%s_%s" % (tag, stamp))
        # ★ 训练参数必须以 4_训练.py 的 TRAIN 为底 —— 这里直接调 trainer.main()，
        #   不走 4_训练.py 的 main()，所以 label_mode/diff_channels 这些默认值
        #   必须自己带过来，否则快测会变成 event 模式（那就测错东西了）。
        import importlib
        m4 = importlib.import_module("4_训练")
        params = dict(m4.TRAIN)
        params.update({
            "epochs": a.epochs,
            "min_epochs": max(1, a.epochs // 2),
            "patience": max(3, a.epochs // 2),
            "frame_event_stride": a.event_stride,
            "workers": a.workers,
            "batch_size": a.batch_size,
        })
        argv = ["4_训练.py", "--sessions", *dirs, "--out", out,
                *m4.train_params_to_argv(params), *extra]
        print("[快测] 只用 1/%d 的按键，练 %d 轮 -> %s"
              % (a.event_stride, a.epochs, os.path.basename(out)))
        print("[快测] 考卷：%s（从不参与训练）  阈值 %.2f" % (test_s, a.thr))
        t0 = time.time()
        old_argv = sys.argv
        try:
            sys.argv = argv
            from core import trainer
            trainer.main()
        finally:
            sys.argv = old_argv
        dt = time.time() - t0
        run_dir = out
    else:
        run_dir = a.run or ""
        dt = 0.0
        tag = a.tag or os.path.basename(run_dir)
    if not run_dir or not os.path.isdir(run_dir):
        print("[快测] 没有产出目录，打分跳过")
        return 1

    print("[快测] 开始打分 …")
    rec = run_eval(run_dir, test_s, a.thr)
    if rec is None:
        print("[快测] 打分失败")
        return 1
    # 综合分只用来排序，别当绝对好坏：误触发的代价大约是漏按的 1.5 倍
    # （漏按会撞死；误触发会打断玩家动作，但通常还有补救机会）
    score = rec["recall"] - 1.5 * rec["n_mid"]
    row = [tag, "%.1f" % rec["recall"], "%.1f" % rec["n_mid"],
           "%.1f" % rec["shortN"], "%.1f" % score, "%.0f" % dt]
    os.makedirs(os.path.dirname(BOARD), exist_ok=True)
    new = not os.path.isfile(BOARD)
    with open(BOARD, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["实验", "召回%", "N中间误触发%", "短N召回%", "综合分", "秒"])
        w.writerow(row)
    print("")
    print("=" * 62)
    print("  实验 %s" % tag)
    print("  动作召回          %6.1f%%" % rec["recall"])
    print("  N段中间误触发     %6.1f%%   <- 越低越好" % rec["n_mid"])
    print("  短N(3~6帧)召回    %6.1f%%" % rec["shortN"])
    print("  综合分            %6.1f" % score)
    _pc = rec.get("per_class") or {}
    if _pc:
        print("  分类召回          " + "  ".join("%s %.1f%%" % (k, v)
                                                 for k, v in sorted(_pc.items())))
    print("  这次花了          %6.0f 秒" % dt)
    print("=" * 62)
    print("  参考（全量训练的最好结果）：召回 92.5% / 误触发 3.0% / 短N 90.3%（旧按键级模型）")
    print("  成绩表：%s" % BOARD)
    return 0


if __name__ == "__main__":
    sys.exit(main())
