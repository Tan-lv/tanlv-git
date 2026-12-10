# -*- coding: utf-8 -*-
r"""帧级采样器：按「帧级唯一标签」组织训练样本（方案 §3~§5）。

和旧做法的区别：
    旧：每个按键 → 正样本 1 个 + 它在 ±offset 处合成若干 N（前后重复、短 N 直接丢）
    新：先把整段游玩重组成**连续帧时间轴**（core/timeline.py），给每一帧一个唯一标签，
        然后**按帧**采样：
          · 动作正样本 = 事件决策帧 c_i = t_i - d
          · N 样本     = 只在 N 候选段里采（按段去重，短段过采样，长段限流）
          · ignore 帧  = 不采（但它在窗口里照样是上下文）

为什么能治"短 N 学不到"：
    短 N 段（3~6 帧）不再被丢弃，而是**整段每帧都采**并进入训练集，权重自然更高。

帧差通道（可选）：
    在 3K 个图像通道之外，再加 2 个通道：|gray[-1]-gray[-3]| 和 |gray[-1]-gray[0]|，
    分别对应 ~67ms / ~167ms 的运动量。实测"把 6 帧替换成同一帧"会让事件召回掉 22 个点，
    说明模型很依赖运动；这 2 个通道把运动显式喂进去，几乎不增加算力。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from . import timeline as TL
from .dataset import (build_eval_transform, build_model_input, flatten_frames,
                      model_in_channels, speed_to_z, to_video_tensor)

# ★ 曾经这里是一张白名单 ("A","D","S","W","G")，漏了 Q —— 后果是 Q 事件在帧级
#   模式里一个样本都造不出来，而且**不报错**：Q 还在 labels 里，模型永远学不到，
#   日志只会看到一个莫名其妙的 2572 倍类别权重。
#   现在改成"只要不是 N 就是动作"，以后加按键不用再动这里（让数据说话）。
ACTIONS = ("A", "D", "S", "W", "G", "Q")   # 仅用于文档/外部引用
NON_ACTION = ("N", "?")


@dataclass
class FrameItem:
    sess: str
    q: int          # 查询帧在时间轴里的下标
    label: str
    speed: float
    kind: str       # "action" / "n_short" / "n_approach" / "n_post" / "n_long"


def plan_items(session_dirs: Sequence[str], d_ms: float = 200.0, b_ms: float = 67.0,
               t_act_ms: float = 67.0, l_n_hard_ms: float = 100.0,
               n_ratio: float = 1.0, n_max_per_seg: int = 6,
               n_approach: int = 4, approach_fore_ms: float = 600.0,
               post_offsets: Sequence[float] = (150.0, 250.0, 350.0),
               short_share: float = 0.25, edge_first: bool = True,
               event_stride: int = 1,
               split: Optional[Tuple[str, ...]] = None) -> Tuple[Dict, List[FrameItem]]:
    """为若干会话规划训练条目。

    返回 (timelines, items)。timelines 是 {会话名: [Frame...]}，items 已按 split 过滤。
    split=None 表示要全部会话；否则只保留 sessions 名在 split 里的。

    ★ 2026-11-11（第一次真跑完 138 轮、结果"该不动时乱按"）：
      帧级标注把**所有**非动作区的帧都叫 N，但其中两类性质完全不同，混在一个池子里采样会出事：
        · 空白期（前方空旷）：太好学，占满 N 名额，模型对"真正难"的帧没机会学；
        · 动作前 [d+b, 600]ms（障碍已经出现、但还没到该出手的时候）：**这一类才是旧流程
          的「障碍还远」负样本**，也正是"动作偏早/该等乱按"的唯一解药。
      实测（ZQ2，thr 0.85）：旧流程模型在"干净 N / 长 N 中段"上误触发 10.4% / 3.4%，
      帧级第一版是 29.9% / 26.3% —— 塌得最厉害的两类，恰恰是新流程**没有专门采**的那类。
      所以这里补两条：
        ① 每个事件前 [-approach_fore_ms, -(d+b)] 这段单独采 n_approach 帧（kind="n_approach"）；
        ② 长 N 段改为**两端优先**（贴段边界的帧最难，原来 np.linspace 均匀采，中间空旷帧占多数）。

    ★ event_stride（快速验证用）：每 k 个按键只取 1 个。动作样本和"跟着事件走"的两类 N
      （动作前/动作后）一起等比缩水，N 名额 cap = 动作数 × n_ratio 也跟着缩，
      所以**整份训练集的组成比例基本不变**，只是总量变成 1/k —— 一轮训练时间也接近 1/k。
      只想快速看"改采样/改参数有没有用"的时候用它，别用它做最终模型。
    """
    _key = tuple(os.path.abspath(d) for d in session_dirs)
    if _key not in _TL_CACHE:
        _TL_CACHE[_key] = TL.build_timeline(list(session_dirs))
    timelines = _TL_CACHE[_key]
    items: List[FrameItem] = []
    for sess, tl in timelines.items():
        if not tl:
            continue
        if split is not None and sess not in split:
            continue
        ts = np.array([f.t for f in tl])
        # 直接复用时间轴的帧级标签（assign_frame_labels 会把 label 写回 Frame）
        TL.assign_frame_labels(tl, _events_of_session(session_dirs, sess),
                               30.0, d_ms, b_ms, t_act_ms, l_n_hard_ms)
        # 快速验证：每 k 个按键只取 1 个（跟着事件走的三类 N 也一起缩，组成比例不变）
        _str = max(1, int(event_stride))
        _ev_str = _events_of_session(session_dirs, sess)[::_str]
        # ① 动作正样本：每个事件一个，查询帧 = 决策帧
        for m in _ev_str:
            lb = str(m["label"])
            if lb in NON_ACTION:          # 任何非 N 标签都当动作，别再维护白名单
                continue
            c = float(m["t_anchor"]) - d_ms / 1000.0
            q = int(np.searchsorted(ts, c, "left"))
            if 0 <= q < len(tl):
                items.append(FrameItem(sess, q, lb, float(m.get("speed_px_s") or 0.0), "action"))
        # ①b 「障碍还远」：动作责任区**之前**那一段空白（障碍已出现、还不该出手）
        if n_approach > 0:
            _hi_ms = -(d_ms + b_ms)          # 责任区起点（按键时刻往前 d+b）
            _lo_ms = min(_hi_ms - 33.0, -abs(approach_fore_ms))
            for m in _ev_str:
                if str(m["label"]) in NON_ACTION:
                    continue
                t_act = float(m["t_anchor"])
                i0 = int(np.searchsorted(ts, t_act + _lo_ms / 1000.0, "left"))
                i1 = int(np.searchsorted(ts, t_act + _hi_ms / 1000.0, "left"))
                cand = [q for q in range(i0, i1) if tl[q].label == "N"]
                if len(cand) < 3:
                    continue
                k = min(len(cand), int(n_approach))
                for jj in np.linspace(0, len(cand) - 1, k).astype(int):
                    q = cand[int(jj)]
                    items.append(FrameItem(sess, q, "N", float(tl[q].speed), "n_approach"))
        # ①c 「换道动画中」：按键之后的一小段 —— 已经按过了，别再按同一个方向。
        #   这是旧流程贡献最大的那类负样本（实测 4417 个），帧级第一版把它弄丢了，
        #   结果"换道过程中继续按"的误触发从 10.4% 涨到 29.9%。
        for off in (post_offsets or ()):
            for m in _ev_str:
                if str(m["label"]) in NON_ACTION:
                    continue
                q = int(np.searchsorted(ts, float(m["t_anchor"]) + float(off) / 1000.0,
                                        "left"))
                if 0 <= q < len(tl) and tl[q].label == "N":
                    items.append(FrameItem(sess, q, "N", float(tl[q].speed), "n_post"))
        # ② N 样本：按 N 段去重，短段过采样
        i = 0
        while i < len(tl):
            if tl[i].label != "N":
                i += 1
                continue
            j = i
            while j + 1 < len(tl) and tl[j + 1].label == "N":
                j += 1
            n = j - i + 1
            if n >= 3:
                kind = "n_short" if n <= 6 else "n_long"
                if n <= 6:
                    picks = range(i, j + 1)                    # 短 N：整段都采
                elif edge_first:
                    # 长 N：**两端优先** —— 贴着段边界的帧最难（障碍刚出现/刚消失），
                    # 段中间往往是"前方空旷"，白送分还会冲淡难样本。
                    k = min(n, n_max_per_seg)
                    half = max(1, k // 2)
                    left = list(range(i, min(i + half, j + 1)))
                    right = list(range(max(i, j - (k - half) + 1), j + 1))
                    picks = sorted(set(left + right))
                else:
                    k = min(n, n_max_per_seg)
                    picks = np.linspace(i, j, k).astype(int)   # 长 N：均匀限流
                for q in picks:
                    items.append(FrameItem(sess, int(q), "N", float(tl[q].speed), kind))
            i = j + 1
    # ③ 负样本封顶：N 总数 <= 正样本数 × n_ratio
    #   ★ 配额怎么分（这是第一次真跑踩出来的坑）：
    #     短 N 段一共有 7533 帧，如果"短 N 全留"，9059 的额度就被它吃掉 83%，
    #     「动作前 N（治太早）」「动作后 N（治动画中乱按）」「长 N」每类只剩 500 出头 ——
    #     而实测塌掉的恰恰是这两类。所以短 N 只拿 short_share（默认 25%），剩下三份**平分**，
    #     谁采不满就把余量让给别人。短 N 仍然拿到 4000+ 个（相对它的自然频率已经严重过采样）。
    #   注：配额是**先分名额、后去重**。先去重会让"谁先占坑谁赢"，把另外两类挤死。
    pos = [x for x in items if x.kind == "action"]
    neg_all = [x for x in items if x.kind != "action"]
    cap = int(len(pos) * max(0.0, n_ratio)) if n_ratio > 0 else len(neg_all)
    if len(neg_all) > cap:
        _short = [x for x in neg_all if x.kind == "n_short"]
        # ★ 2026-11-11 第二轮：45% 还是太多。短 N（两下之间）是**最像动作**的一类帧，
        #   占一半会让模型学成"再等等"——实测召回从 85.7% 掉到 78.2%，D 类最惨（91.6%→60.2%）。
        #   现在只给它 short_share（默认 25%），干净的两类（动作前/动作后）拿主导权。
        _picked = _short[:min(len(_short), int(cap * float(short_share)))]
        _left = cap - len(_picked)
        _pool = {k: [x for x in neg_all if x.kind == k]
                 for k in ("n_approach", "n_post", "n_long")}
        _rest = list(_pool)
        while _left > 0 and _rest:
            _share = max(1, _left // len(_rest))
            _moved = False
            for _k in list(_rest):
                _n = min(_share, _left)
                _take = _pool[_k][:_n]
                _picked += _take
                _pool[_k] = _pool[_k][len(_take):]
                _left -= len(_take)
                if _take:
                    _moved = True
                if not _pool[_k]:
                    _rest.remove(_k)
                if _left <= 0:
                    break
            if not _moved:
                break
        neg = _picked
    else:
        neg = neg_all
    # ④ 去重：同一帧可能被两类同时选中（比如"动作前 N"正好落在短 N 段里）
    _seen, _out = set(), []
    for x in pos + neg:
        key = (x.sess, x.q, x.label)
        if key in _seen:
            continue
        _seen.add(key)
        _out.append(x)
    return timelines, _out


_EV_CACHE: Dict[str, List[dict]] = {}
_TL_CACHE: Dict[tuple, Dict] = {}      # plan_items 会被 train/val/test 各调一次，时间轴只建一次


def _events_of_session(session_dirs: Sequence[str], sess: str) -> List[dict]:
    if sess not in _EV_CACHE:
        for sd in session_dirs:
            if os.path.basename(sd.rstrip("\\/")) == sess:
                _EV_CACHE[sess] = TL.events_of(sd)
                break
        else:
            _EV_CACHE[sess] = []
    return _EV_CACHE[sess]


class FrameDataset(Dataset):
    """按查询帧取 K 帧因果窗口。label 直接来自帧级标注。"""

    def __init__(self, timelines: Dict[str, List[TL.Frame]], items: List[FrameItem],
                 labels: Sequence[str], cfg, img_size: int = 224, K: int = 6,
                 stride: int = 1, transform=None, use_diff: bool = False,
                 use_speed: bool = False, train: bool = False,
                 mirror_ad: float = 0.0, mirror_keep: float = 0.0):
        self.tl = timelines
        self.items = list(items)
        self.labels = list(labels)
        self.lab2i = {lb: i for i, lb in enumerate(self.labels)}
        self.cfg = cfg
        self.K = int(K)
        self.stride = max(1, int(stride))
        self.use_diff = bool(use_diff)
        self.use_speed = bool(use_speed)
        self.transform = transform or build_eval_transform(img_size)
        self.train = train
        self.mirror_ad = float(mirror_ad or 0.0)
        self.mirror_keep = float(mirror_keep or 0.0)
        self.AD_PAIRS = {"A": "D", "D": "A"}
        self.KEEP_KEYS = {"W", "S", "G", "Q"}

    def __len__(self):
        return len(self.items)

    def _window(self, it: FrameItem) -> Optional[np.ndarray]:
        tl = self.tl[it.sess]
        q = it.q
        idx = [q - i * self.stride for i in range(self.K - 1, -1, -1)]
        if idx[0] < 0:
            return None
        return np.stack([TL.read_frame(tl[i]) for i in idx])

    def __getitem__(self, i: int):
        it = self.items[i]
        fr = self._window(it)
        if fr is None:                       # 时间轴开头凑不齐 K 帧：退回最近的完整窗口
            it = FrameItem(it.sess, max(self.K - 1, it.q), it.label, it.speed, it.kind)
            fr = self._window(it)
        x = self.transform(to_video_tensor(fr))          # (K,3,H,W)  float
        # 左右镜像（必须在拼帧差**之前**翻，否则帧差的方向就错了）
        lb = it.label
        _p = self.mirror_ad if lb in self.AD_PAIRS else (
            self.mirror_keep if lb in self.KEEP_KEYS else 0.0)
        if _p > 0 and float(torch.rand(1).item()) < _p:
            x = torch.flip(x, dims=[-1])
            if lb in self.AD_PAIRS:
                lb = self.AD_PAIRS[lb]
        flat = build_model_input(x, use_diff=self.use_diff, use_speed=self.use_speed,
                                 speed_px_s=it.speed)
        y = self.lab2i.get(lb, self.lab2i.get("N", 0))
        return flat, y

    # ---------- 统计 ----------
    def class_counts(self) -> Dict[str, int]:
        from collections import Counter
        c = Counter(x.label for x in self.items)
        return {lb: c.get(lb, 0) for lb in self.labels}


class SegmentShuffleSampler:
    """按时间块打乱的采样器（训练/验证都建议用）。

    为什么不能直接 shuffle=True 实测（18118 条目 / 4 workers / batch 32）：
        全随机顺序下，相邻两个条目几乎一定来自不同的胶片条 ->
        每取一个条目都要重新解码**一整条**胶片条（横向拼接的 35 帧），
        解码成了瓶颈，一轮 14 分钟。
        改成"块顺序打乱、块内保持时间顺序"后，同一块里的 35 个条目共用同一张胶片条，
        JPEG 只解码一次（core/timeline.read_frame 有缓存）。

    打乱程度没丢：块顺序**每轮都重排**（seed + epoch），块大小默认 15 秒 ≈ 450 帧。
    """

    def __init__(self, items: List[FrameItem], timelines: Dict[str, List[TL.Frame]],
                 seconds: float = 15.0, seed: int = 0, shuffle: bool = True):
        self.seconds = max(0.5, float(seconds))
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        groups: Dict[tuple, List[tuple]] = {}
        for i, it in enumerate(items):
            tl = timelines.get(it.sess) or []
            t = tl[it.q].t if 0 <= it.q < len(tl) else 0.0
            groups.setdefault((it.sess, int(t / self.seconds)), []).append((t, i))
        # 块内按**时间**排（items 的顺序是"动作在前、N 在后"，不能直接拿来用）
        self.groups = [[i for _, i in sorted(v)] for v in groups.values()]

    def __iter__(self):
        import random
        order = list(range(len(self.groups)))
        if self.shuffle:
            random.Random(self.seed * 1000003 + self.epoch).shuffle(order)
            self.epoch += 1
        for g in order:
            yield from self.groups[g]

    def __len__(self) -> int:
        return sum(len(g) for g in self.groups)


def plan_stats(items: List[FrameItem]) -> dict:
    from collections import Counter
    c = Counter(x.label for x in items)
    k = Counter(x.kind for x in items)
    return dict(labels=dict(c), kinds=dict(k), n=len(items))


KIND_NAMES = {"action": "动作正样本", "n_short": "短N(两下之间)",
              "n_approach": "动作前N(障碍还远)", "n_post": "动作后N(动画中)",
              "n_long": "长N(空旷段)"}
