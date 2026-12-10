# -*- coding: utf-8 -*-
"""读取"胶片条"格式的多帧数据集。

一个样本 = 一张横向拼接的 JPEG（frame_w * n 帧，中间用 sep 像素分隔）
           + meta.jsonl 里的一行元数据（每帧相对按键时刻的毫秒偏移）

关键点：输入给模型的帧是离线从保存窗口里"切"出来的，所以
input_frames / input_end_offset_ms / input_stride 随时可以改，
不需要重新采集数据。
"""
from __future__ import annotations

import bisect
import json
import os
from collections import Counter, OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from .config import Config
from .config import EXCLUDE_LABELS as _EXCLUDE_LABELS

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ======================================================================
#  元数据
# ======================================================================
def load_session(root: str, skip_missing: bool = True) -> List[dict]:
    """读取一个会话目录下的 meta.jsonl。

    ★ 2026-09-23：meta.jsonl 里记着胶片条文件名，但文件可能在磁盘上丢了
      （删除/移动过数据集、写盘失败……）。以前这会一路传到 DataLoader 里变成
      FileNotFoundError，**训到第一个 epoch 才炸**（训练白等）。
      现在这里就检查一遍，缺文件的样本直接跳过并报数，训练照常跑。
    """
    path = os.path.join(root, "meta.jsonl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 {path}")
    out = []
    n_missing = 0
    n_excluded = 0
    missing_eg: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                m = json.loads(line)
            except Exception:
                n_missing += 1
                continue
            m["_root"] = root
            # ★ 整个项目不再使用的类别（见 core/config.py 的 EXCLUDE_LABELS）。
            #   数据其实已经被 tools\剔除标签.py 移走了，这里是第二道保险：
            #   万一以后有人把数据搬回来、或者旧会话里还留着，也不会偷偷进训练。
            if str(m.get("label", "")).upper() in _EXCLUDE_LABELS:
                n_excluded += 1
                continue
            if skip_missing:
                rel = str(m.get("file", "")).replace("/", os.sep).replace("\\", os.sep)
                if rel and not os.path.isfile(os.path.join(root, rel)):
                    n_missing += 1
                    if len(missing_eg) < 5:
                        missing_eg.append(str(m.get("id", "?")))
                    continue
            out.append(m)
    if n_excluded:
        print(f"[data] {os.path.basename(str(root))}: 跳过 {n_excluded} 条"
              f"「不再使用的类别」样本（core/config.py 的 EXCLUDE_LABELS = "
              f"{sorted(_EXCLUDE_LABELS)}）")
    if n_missing:
        print(f"[data] ⚠ {os.path.basename(str(root))}: 有 {n_missing} 条记录的文件在磁盘上找不到"
              f"（例如 {', '.join(missing_eg)}），已跳过；"
              f"想彻底清掉就跑 tools\\fix_missing_samples.py")
    return out


def load_sessions(roots: Sequence[str]) -> List[dict]:
    samples: List[dict] = []
    for r in roots:
        samples.extend(load_session(r))
    return samples


# ======================================================================
#  帧选择（训练与部署共用，必须完全一致）
# ======================================================================
def select_window_indices(meta: dict, frames: int, stride: int,
                         end_offset_ms: float) -> List[int]:
    """从胶片条里挑 frames 帧，要求每帧的时间戳都 <= end_offset_ms（相对按键时刻）。

    end_offset_ms 为负 = 按键之前（正常样本）；
    为正 = 按键之后（从换道动画里合成的 N 类负样本）。
    """
    times = meta["frame_times_ms"]
    n = len(times)
    stride = max(1, int(stride))
    cand = [i for i in range(n) if times[i] <= end_offset_ms + 1e-6]
    if not cand:                      # 窗口太短时退化为"最早可用的帧"
        cand = [0]

    idx: List[int] = []
    pos = len(cand) - 1
    while len(idx) < frames and pos >= 0:
        idx.append(cand[pos])
        pos -= stride
    while len(idx) < frames:          # 仍然不够就复制最早的一帧
        idx.append(cand[0])
    return sorted(idx)                # 恢复成时间顺序（旧 -> 新）


def select_input_indices(meta: dict, cfg: Config) -> List[int]:
    """正常样本：窗口结束于按键前 input_end_offset_ms，即全部帧都在按键之前。"""
    return select_window_indices(meta, cfg.input_frames, cfg.input_stride,
                                 -cfg.input_end_offset_ms)


def window_available(meta: dict, frames: int, stride: int,
                     end_offset_ms: float) -> bool:
    """该胶片条里能不能凑出一个**完整**的窗口（不靠复制最早一帧凑数）。

    select_window_indices 在帧不够时会退化成复制最早一帧，那对负样本是致命的
    （会把「更早」的窗口做成一堆重复帧）。所以合成负样本前必须先卡一下：
    旧数据 save_pre_ms=300 时，按键前 250ms 的窗口就是不完整的，直接跳过。
    """
    times = meta["frame_times_ms"]
    stride = max(1, int(stride))
    cand = sum(1 for t in times if t <= end_offset_ms + 1e-6)
    return cand >= (frames - 1) * stride + 1


def synth_neg_allowed(m: dict, cfg: Config) -> bool:
    """这个样本能不能在它周围合成 N 类负样本？

    ★ 2026-09-24（用户）：**碰撞操作**样本是人工从"撞车那一刻"挑帧标的，
      它前后那些帧全是撞车/被警察追的画面，标成"此刻该不动"的 N 是标签噪声。
      所以这类样本只当正样本用，不在它身上合成负样本。

    注意：它的 t_anchor **仍要参与"空档"判断**（anchors 是全体的），
    否则别的样本会误以为"附近没人按过键"，反而合成出脏负样本。
    """
    if m.get("no_synth_neg"):
        return False
    kinds = set(getattr(cfg, "no_synth_neg_kinds", None) or ())
    if str(m.get("kind", "")) in kinds:
        return False
    sess = set(getattr(cfg, "no_synth_neg_sessions", None) or ())
    root = str(m.get("_root", "")).rstrip("\\/")
    if root and sess and os.path.basename(root) in sess:
        return False
    return True


def build_animation_negatives(all_samples: Sequence[dict], cfg: Config,
                              labels: Optional[Sequence[str]] = None
                              ) -> List[Tuple[int, float]]:
    """找出可以从"换道动画"合成 N 类负样本的按键样本。

    返回 [(样本下标, end_offset_ms), ...]。

    判据（很重要，否则会引入标签噪声）：只有当这个按键之后至少
    animation_neg_min_gap_ms 毫秒内没有再按任何键，才认为"当时确实不该动"。
    否则那段时间里人其实又做了决策，硬标成 N 是错的。
    """
    if not getattr(cfg, "animation_neg_enabled", True):
        return []
    if labels is not None and "N" not in labels:
        return []
    ends = list(getattr(cfg, "animation_neg_end_ms", ()) or [])
    if not ends:
        return []
    need_ms = max(ends)
    # ★ 2026-11-05（用户："按键 N 收集的数据要和 AWSD 一样取正和负数据"）：
    #   cfg.n_as_anchor=True 时，N 按键也当锚点 —— N 按下那一刻之后的那几个窗口
    #   同样会生成 N 样本（对 N 来说"之后的窗口"就是普通跑动画面，标 N 是对的）。
    _allow_n = bool(getattr(cfg, "n_as_anchor", False))
    key_idx = [i for i, m in enumerate(all_samples)
               if (m["label"] != "N" or _allow_n)]
    anchors = sorted(all_samples[i]["t_anchor"] for i in key_idx)
    out: List[Tuple[int, float]] = []
    for i in key_idx:
        m = all_samples[i]
        if not synth_neg_allowed(m, cfg):
            continue                      # ★ 碰撞操作/人工挑帧样本：不在它身上合成
        times = m["frame_times_ms"]
        if not times:
            continue
        # ★ 2026-11-04（冒烟测试踩到的坑）：原来用 max(ends) 一刀切，
        #   只要有一个偏移超过采集的后置窗口（save_post_ms，常见 400ms），
        #   **所有样本都会被跳过** —— 换道动画负样本变成 0，而且日志里看不出原因。
        #   改成逐样本过滤：窗口不够长的那个偏移丢掉，其它的照常生成。
        ok_ends = [e for e in ends if times[-1] >= e]
        if not ok_ends:
            continue                      # 后置窗口比所有偏移都短（旧数据），跳过
        t = m["t_anchor"]
        k = bisect.bisect_right(anchors, t + 1e-6)
        gap_ms = (anchors[k] - t) * 1000.0 if k < len(anchors) else 1e9
        if getattr(cfg, "animation_neg_per_offset_gate", True):
            # ★ 2026-11-08（用户："W 后很快按 S，中间的 N 全被丢掉了，模型学会了立刻连按"）：
            #   逐个偏移判断。窗口结束于 t+e；模型在 t+e 时刻要输出的是
            #   "t+e+提前量 会发生什么"。下一次按键只要不在那个时刻附近，这个 e 就合法。
            _lead = float(getattr(cfg, "input_end_offset_ms", 0) or 0)
            _margin = float(getattr(cfg, "animation_neg_gate_margin_ms", 120))
            for e in ok_ends:
                if gap_ms < e + _lead + _margin:
                    continue                     # 这个偏移离下一次按键太近，跳过
                out.append((i, float(e)))
        else:
            # 老行为：一刀切 —— 700ms 内有按键就整个锚点放弃（正因为这个，
            # 60% 的 W->S 连按中间一个 N 样本都没有）
            if gap_ms < getattr(cfg, "animation_neg_min_gap_ms", 700):
                continue
            for e in ok_ends:
                out.append((i, float(e)))
    return out


def build_approach_negatives(all_samples: Sequence[dict], cfg: Config,
                             labels: Optional[Sequence[str]] = None
                             ) -> List[Tuple[int, float]]:
    """找出可以从「障碍已出现但还不该动」合成 N 类负样本的按键样本。

    返回 [(样本下标, end_offset_ms), ...]（end_offset_ms 为负 = 按键之前）。

    治的是模型的「动作偏早」：模型只学过「按键前那一小段画面 -> 动作」，会把
    动作往更早的时刻泛化，表现为障碍还远就换道。这里把更早的那截窗口标成 N，
    显式教它「看到障碍但还早，先别动」。

    两个必要条件（否则是标签噪声）：
      1) 窗口必须完整（save_pre_ms 够长）—— 旧数据会自动跳过；
      2) 这一段之前必须安静：上一个按键要在窗口起点再往前 quiet_margin 以上。
         否则那段画面其实是上一次动作的动画，标成 N 会和正样本打架。
    """
    if not getattr(cfg, "approach_neg_enabled", False):
        return []
    if labels is not None and "N" not in labels:
        return []
    ends = [float(e) for e in (getattr(cfg, "approach_neg_end_ms", ()) or ())]
    if not ends:
        return []
    stride = max(1, int(cfg.input_stride))
    span = ((cfg.input_frames - 1) * stride * 1000.0
            / max(float(cfg.save_fps), 1e-6))
    # ★ 2026-11-05（踩过两次的坑）：负样本窗口绝不能和**正样本窗口**重叠，否则同一批
    #   帧同时被标成"该按"和"别按"，是纯噪声。
    #   正样本窗口 = [-(E+span), -E]；负样本窗口 = [e-span, e]。
    #   不重叠要求：e <= -(E+span)。
    #   实测 end_offset 从 0 改成 200 后，原来 -250 的偏移就和正样本重叠了 117ms（3.5 帧）。
    _E = float(getattr(cfg, "input_end_offset_ms", 0) or 0)
    _pos_start = -(_E + span)
    _ends_ok = [e for e in ends if e <= _pos_start + 1e-6]
    if _ends_ok != ends:
        cfg._approach_dropped = [e for e in ends if e not in _ends_ok]
    ends = _ends_ok
    if not ends:
        return []
    margin = float(getattr(cfg, "approach_neg_quiet_margin_ms", 250))
    # ★ 2026-11-05：同上，允许 N 当锚点（"我主动什么都没做"正是最好的"障碍还远"锚点）
    _allow_n = bool(getattr(cfg, "n_as_anchor", False))
    key_idx = [i for i, m in enumerate(all_samples)
               if (m["label"] != "N" or _allow_n)]
    anchors = sorted(all_samples[i]["t_anchor"] for i in key_idx)
    out: List[Tuple[int, float]] = []
    for i in key_idx:
        m = all_samples[i]
        if not synth_neg_allowed(m, cfg):
            continue                      # ★ 碰撞操作/人工挑帧样本：不在它身上合成
        t = m["t_anchor"]
        k = bisect.bisect_left(anchors, t - 1e-6)
        prev_gap_ms = (t - anchors[k - 1]) * 1000.0 if k > 0 else 1e9
        for e in ends:
            if prev_gap_ms < abs(e) + span + margin:
                continue                      # 前面刚按过键，这段不干净
            if not window_available(m, cfg.input_frames, stride, e):
                continue                      # 采集窗口不够长（旧数据）
            out.append((i, e))
    return out


def negatives_for_subset(all_samples: Sequence[dict], split_idx: Sequence[int],
                         cfg: Config, labels: Optional[Sequence[str]] = None
                         ) -> List[Tuple[int, float]]:
    """先在全体样本上判定空档，再映射成子集内的局部下标（避免跨子集漏判）。

    两类负样本合并返回：换道动画中（按键之后）+ 障碍还远（按键之前）。
    """
    glob = (build_animation_negatives(all_samples, cfg, labels)
            + build_approach_negatives(all_samples, cfg, labels))
    pos = {g: loc for loc, g in enumerate(split_idx)}
    return [(pos[g], e) for g, e in glob if g in pos]


def negative_breakdown(all_samples: Sequence[dict], split_idx: Sequence[int],
                       cfg: Config, labels: Optional[Sequence[str]] = None
                       ) -> Dict[str, int]:
    """统计一个子集里两类负样本各有多少（给训练日志用）。"""
    pos = set(split_idx)
    anim = build_animation_negatives(all_samples, cfg, labels)
    appr = build_approach_negatives(all_samples, cfg, labels)
    return {"anim": sum(1 for g, _ in anim if g in pos),
            "approach": sum(1 for g, _ in appr if g in pos)}


# 胶片条解码缓存（每个进程一份）。
#
# 为什么要它：一个按键样本会派生 1 个正样本 + 1~2 个负样本，它们**共用同一张胶片条**。
# 没有缓存时每个条目都要重新解码一次 780KB 的 JPEG（实测 23ms），占单条目耗时一半以上。
# 配合 GroupShuffleSampler（让同一条目的条目连续出现），解码次数能降到 1/2.5 左右。
#
# 上限只留 3 条，不是拍脑袋 —— 分组打乱保证同一张胶片条的条目**连续**出现，
# 所以缓存留着"当前这一张"就够了。实测上限 2 和上限 48 的命中率完全一样。
#
# ⚠️ 别调大：DataLoader 每个 worker 是一个独立进程，各有一份缓存。
#    每条解压后 7.9MB（8954x293x3），上限 N 条 -> 每个 worker 占 N x 7.9MB。
#    8 workers x 48 条 = 3.0GB —— 实测直接把内存打爆，报 MemoryError。
#    现在 8 workers x 3 条 = 190MB，安全。
_STRIP_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_STRIP_CACHE_MAX = 3
_SHORT_STRIP_WARNED = set()      # 已经提示过"胶片条偏短"的文件，避免刷屏


def clear_strip_cache() -> None:
    """清空解码缓存（换数据集 / 长时间训练时手动调一下）。"""
    _STRIP_CACHE.clear()


def read_strip(meta: dict, indices: Sequence[int]) -> np.ndarray:
    """从胶片条里取出指定帧，返回 (K, H, W, 3) uint8。带解码缓存。"""
    fw, fh, sep = meta["frame_w"], meta["frame_h"], meta["sep"]
    path = os.path.join(meta["_root"], meta["file"])
    img = _STRIP_CACHE.get(path)
    if img is None:
        img = np.asarray(Image.open(path).convert("RGB"))
        _STRIP_CACHE[path] = img
        while len(_STRIP_CACHE) > _STRIP_CACHE_MAX:
            _STRIP_CACHE.popitem(last=False)   # 丢最旧的
    else:
        _STRIP_CACHE.move_to_end(path)
    out = np.empty((len(indices), fh, fw, 3), dtype=np.uint8)
    # ★ 2026-11-08（用户训练崩在评估：ValueError: could not broadcast ... (293,0,3)）：
    #   极少数样本的胶片条比 meta 记录的帧数少 1~4 帧（采集时写盘被中断，实测 10507 个里 3 个）。
    #   原来 img[0:fh, x:x+fw] 在越界时会取到**宽度 0** 的切片，直接 broadcast 报错，
    #   把整轮训练/评估搞崩。现在把越界下标夹到最后一帧，必要时补零。
    n_avail = max(1, (img.shape[1] - sep) // (fw + sep) + 1) if img.shape[1] >= fw else 1
    for j, i in enumerate(indices):
        ii = min(max(0, int(i)), n_avail - 1)
        x = ii * (fw + sep)
        patch = img[0:fh, x:x + fw]
        if patch.shape[0] != fh or patch.shape[1] != fw:
            if path not in _SHORT_STRIP_WARNED:
                _SHORT_STRIP_WARNED.add(path)
                print("[data] 胶片条比 meta 记录的短，已夹到最后一帧：%s（条内 %d 帧）"
                      % (os.path.basename(path), n_avail))
            full = np.zeros((fh, fw, 3), dtype=np.uint8)
            hh, ww = min(fh, patch.shape[0]), min(fw, patch.shape[1])
            if hh > 0 and ww > 0:
                full[:hh, :ww] = patch[:hh, :ww]
            patch = full
        out[j] = patch
    return out


# ======================================================================
#  变换
# ======================================================================
def _v2():
    from torchvision.transforms import v2
    return v2


def build_train_transform(img_size: int = 224):
    """训练增强。v2 会对 (T,C,H,W) 的所有时间帧施加**同一套**随机参数，
    保证时序一致（不会出现每帧各裁一块的错位）。

    **故意不加 hue 抖动**，两个原因：
      1) 快：实测单次 ColorJitter 里 hue 就占 210ms/307ms（要转 HSV），
         去掉后整个 __getitem__ 从 407ms 降到约 172ms，一个 epoch 快一倍多。
      2) 对：这游戏里颜色是有语义的（列车/障碍/金币靠颜色区分），
         随机色相抖动会破坏这些线索。亮度/对比度/饱和度抖动足够覆盖
         「模拟器亮度不同」「白天/黑夜关卡」这类真实差异。
    """
    v2 = _v2()
    return v2.Compose([
        v2.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transform(img_size: int = 224):
    v2 = _v2()
    return v2.Compose([
        v2.Resize(img_size, antialias=True),
        v2.CenterCrop(img_size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def to_video_tensor(frames: np.ndarray) -> torch.Tensor:
    """(K,H,W,3) uint8 -> (K,3,H,W) uint8 tensor"""
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)


def flatten_frames(x: torch.Tensor) -> torch.Tensor:
    """(K,3,H,W) -> (K*3,H,W) 通道维堆叠（早融合）"""
    k, c, h, w = x.shape
    return x.reshape(k * c, h, w)


# ======================================================================
#  输入构建的共用工具（2026-11-05）
#  ★ 为什么抽出来：模型可能是 3*K 通道，也可能是 3*K+1（多一个速度标量通道）。
#    以前每个脚本（6_自动玩 / 7_迭代采集 / 5_评估 / attention_report / timing /
#    对比模型）都自己写一遍"取帧 -> 变换 -> flatten"，加通道时得改 5 个地方，
#    漏一个就在运行时崩（热力图"永远计算中"就是这么来的）。
# ======================================================================
def meta_in_channels(meta: dict) -> int:
    """模型要几个输入通道：优先用 meta 记的，老模型没有这个字段就按 3*K 算。"""
    return int(meta.get("in_channels") or (int(meta["in_frames"]) * 3))


def speed_to_z(speed_px_s) -> float:
    """速度 -> 归一化标量。训练、部署、评估**必须**用同一个公式。"""
    import math
    return min(math.log1p(max(0.0, float(speed_px_s or 0.0))) / 4.6, 2.0)


def append_speed_channel(x, speed_px_s):
    """给 (C,H,W) 张量追加一个"整图填同一个值"的速度通道。"""
    import torch as _t
    z = speed_to_z(speed_px_s)
    return _t.cat([x, _t.full((1, x.shape[-2], x.shape[-1]), z, dtype=x.dtype)], dim=0)


def build_model_input(x_frames, use_diff: bool = False, use_speed: bool = False,
                      speed_px_s=0.0):
    """把已归一化的 (K,3,H,W) 帧拼成模型输入 (C,H,W)。

    ★ 2026-11-10：训练 / 评估 / 部署**三处共用这一份**，否则通道数一改就漏一处。
      基础：3K 个图像通道（6 帧早融合）
      可选：+2 个帧差通道 |gray[-1]-gray[-3]|、|gray[-1]-gray[0]|（显式运动量）
      可选：+1 个速度标量通道（整图填同一个值）
    """
    import torch as _t
    x = flatten_frames(x_frames)
    extras = []
    if use_diff:
        g = x_frames.mean(dim=1)                     # (K,H,W) 灰度
        extras.append((g[-1] - g[-3]).abs().unsqueeze(0))
        extras.append((g[-1] - g[0]).abs().unsqueeze(0))
    if use_speed:
        z = speed_to_z(speed_px_s)
        extras.append(_t.full((1, x.shape[-2], x.shape[-1]), z, dtype=x.dtype))
    return _t.cat([x] + extras, dim=0) if extras else x


def model_in_channels(K: int, use_diff: bool = False, use_speed: bool = False) -> int:
    """按开关算出模型该吃几个通道（训练写 meta、部署读 meta，两边都用它）。"""
    return int(K) * 3 + (2 if use_diff else 0) + (1 if use_speed else 0)


def build_input(sample: dict, end_ms: float, transform, meta: dict,
                stride: int = None):
    """从一条样本记录建模型输入张量 (C,H,W)。end_ms 为窗口结束时间（相对按键）。"""
    k = int(meta["in_frames"])
    st = int(stride if stride is not None else meta.get("input_stride", 1))
    idx = select_window_indices(sample, k, st, float(end_ms))
    x = flatten_frames(transform(to_video_tensor(read_strip(sample, idx))))
    if meta.get("speed_input"):
        x = append_speed_channel(x, sample.get("speed_px_s"))
    return x


# ======================================================================
#  Dataset
# ======================================================================
class GroupShuffleSampler(Sampler):
    """按「胶片条」分组打乱：同一张胶片条派生的条目连续出现。

    一个按键样本会派生 1 个正样本 + 1~2 个负样本（换道动画 / 障碍还远），
    它们用的是**同一张**胶片条。默认逐条目乱序时，每个条目都要重新解码一次
    （780KB JPEG，实测 23ms，占单条目耗时一半以上）。
    改成先打乱组、组内按顺序发，配合 read_strip 的解码缓存，
    一张胶片条只解码一次 —— 解码次数降到约 1/2.5。

    随机性没有丢：每个 epoch 重新打乱组顺序（种子 = seed x 大质数 + 第几次）。
    """

    def __init__(self, groups: Sequence[Sequence[int]], seed: int = 42):
        self.groups = [list(g) for g in groups]
        self.seed = int(seed)
        self._iters = 0

    def __iter__(self):
        import random
        self._iters += 1
        order = list(range(len(self.groups)))
        random.Random(self.seed * 1000003 + self._iters).shuffle(order)
        for i in order:
            for j in self.groups[i]:
                yield j

    def __len__(self) -> int:
        return sum(len(g) for g in self.groups)


class MultiFrameDataset(Dataset):
    def __init__(self, samples: Sequence[dict], cfg: Config,
                 transform=None, img_size: int = 224,
                 labels: Optional[Sequence[str]] = None,
                 negatives: Optional[Sequence[Tuple[int, float]]] = None,
                 clip_index_range: Optional[Tuple[float, float]] = None,
                 weights: Optional[Sequence[float]] = None,
                 mirror_ad: float = 0.0,
                 mirror_ws: float = 0.0,
                 mirror_keep=None):
        self.cfg = cfg
        # ★ 2026-11-05（用户要求）：「A、D 方向不要随意翻转 -> 把 A 的数据镜像后
        #   放进 D 里、D 的镜像放进 A 里」。
        #   左移和右移在画面上就是左右镜像，所以：以 mirror_ad 的概率把整段
        #   6 帧水平翻转，并把标签 A<->D 对调。好处有三个：
        #     ① A/D 的样本量实际翻倍（稀有的一侧被补齐）
        #     ② 强制模型学对称的左右判断，不会一边敏锐一边迟钝
        #     ③ 缓解"A 记住的是画面里某个不对称线索"（金币/站台位置）导致的偏科
        #   只对 A/D 做：G（复活弹窗）里有文字，翻转后是乱码，不能翻。
        self.mirror_ad = float(mirror_ad or 0.0)
        self.AD_PAIRS = {"A": "D", "D": "A"}
        # ★ 2026-11-05（用户要求：W/S/G/Q 也能镜像，纯增数据）：
        #   **"翻转但不换标签"** 的类：W(跳) / S(滚) / G(复活) / Q 都在这一档。
        #     · W/S 是垂直动作，左右翻转后仍然是跳/滚
        #     · G 是复活弹窗：虽然里面有文字（翻过来是镜像字），但区分它靠的是
        #       大白框 + 蓝色钥匙按钮 + 人物头像，不是文字笔画；而 G 只有 35 个样本，
        #       翻一倍对稀有类收益更大
        #     · Q 同理（左右翻转不影响它对应的操作）
        #   而 A/D 是**水平**动作，翻转后要**互换标签**（那是"把 A 的数据放进 D 里"）。
        #   N 不翻：它占训练集一半，翻了纯浪费算力。
        #   兼容旧参数名 mirror_ws（等价于 mirror_keep）。
        self.mirror_keep = float(mirror_keep if mirror_keep is not None else (mirror_ws or 0.0))
        self.KEEP_KEYS = {"W", "S", "G", "Q"}
        self.samples = list(samples)
        # ★ 每样本损失权重（来源加权：新数据 / 人工纠正的数据可以给更高权重）。
        #   给了就 __getitem__ 多返回一个 w，训练循环按 w 加权算 loss；
        #   长度 = 真实样本数（合成负样本继承它来源样本的权重）。
        self.weights: Optional[List[float]] = None
        if weights is not None:
            _w = list(weights)
            self.weights = _w + [_w[src] if src < len(_w) else 1.0
                                 for src, _e in (list(negatives or []))]
        self.transform = transform if transform is not None else build_eval_transform(img_size)
        # labels 必须由外部统一传入：否则某个 split 恰好缺一类时映射会错位
        self.labels = list(labels) if labels is not None else sorted({s["label"] for s in self.samples})
        self.label_to_idx: Dict[str, int] = {lab: i for i, lab in enumerate(self.labels)}
        # 合成负样本：(子集内下标, 输入窗口结束于按键后多少 ms)，标签统一为 N
        self.negatives: List[Tuple[int, float]] = list(negatives or [])
        if "N" not in self.label_to_idx:
            self.negatives = []
        self.clip_index_range = clip_index_range

    def __len__(self) -> int:
        return len(self.samples) + len(self.negatives)

    def __getitem__(self, i: int):
        if i < len(self.samples):
            meta = self.samples[i]
            end_ms = -self.cfg.input_end_offset_ms     # 按键之前
            label = meta["label"]
            kind = "real"
        else:
            src, end_ms = self.negatives[i - len(self.samples)]
            meta = self.samples[src]
            label = "N"                                # 角色已经在换道动画中 -> 不该再按
            kind = "anim_neg"
        idx = select_window_indices(meta, self.cfg.input_frames, self.cfg.input_stride, end_ms)
        frames = read_strip(meta, idx)                       # (K,H,W,3)
        x = to_video_tensor(frames)                          # (K,3,H,W)
        x = self.transform(x)                                # 同一套参数作用于所有帧
        # A/D 左右镜像互换（见 __init__ 里的说明）。必须**整段一起翻**，
        # 不能逐帧随机翻，否则时间轴就被打乱了。
        _p = 0.0
        if label in self.AD_PAIRS:
            _p = self.mirror_ad           # A/D：翻转 + 互换标签
        elif label in self.KEEP_KEYS:
            _p = self.mirror_keep         # W/S/G/Q：只翻转，标签不变
        if _p > 0 and float(torch.rand(1).item()) < _p:
            x = torch.flip(x, dims=[-1])
            if label in self.AD_PAIRS:
                label = self.AD_PAIRS[label]
        x = build_model_input(x,
                             use_diff=bool(getattr(self.cfg, "use_diff", False)),
                             use_speed=bool(getattr(self.cfg, "use_speed", False)),
                             speed_px_s=float(meta.get("speed_px_s") or 0.0))
        y = self.label_to_idx[label]
        if self.weights is not None:
            return x, y, float(self.weights[i] if i < len(self.weights) else 1.0)
        return x, y

    def negative_count(self) -> int:
        return len(self.negatives)

    def strip_groups(self) -> List[List[int]]:
        """把条目按来源胶片条分组（配合 GroupShuffleSampler + 解码缓存）。"""
        groups: Dict[str, List[int]] = {}
        for i, m in enumerate(self.samples):
            groups.setdefault(m["file"], []).append(i)
        for local, (src, _e) in enumerate(self.negatives):
            groups.setdefault(self.samples[src]["file"], []).append(len(self.samples) + local)
        return list(groups.values())

    # ---------- 统计 ----------
    def class_counts(self) -> Dict[str, int]:
        from collections import Counter
        c = Counter(s["label"] for s in self.samples)
        return {lab: c.get(lab, 0) for lab in self.labels}


# ======================================================================
#  划分（重点：按时间分块，避免相邻帧泄漏到不同集合）
# ======================================================================
def split_indices(samples: Sequence[dict], train_ratio=0.7, val_ratio=0.15,
                  mode: str = "time_balanced", seed: int = 42,
                  boundary_gap: int = 0, segment_seconds: float = 15.0,
                  n_segments: Optional[int] = None) -> Dict[str, List[int]]:
    """返回 {'train': [...], 'val': [...], 'test': [...]}（样本下标）。

    mode="time_balanced"（默认，推荐）:
        先把时间轴切成若干"段"（默认每段 ~15 秒），整段是划分的最小单位，
        **同一段内的样本永远待在同一个集合里**；再把各段贪心地分配给三个集合，
        使每个集合的类别分布尽量贴近目标比例。
        这样既避免了相邻帧泄漏（跨段的帧在时间上已相距很远），
        又不会像纯时间分块那样"把整个类别切进某一个集合"。

    mode="time_block":
        按时间排序后直接切三段连续区间。相邻帧不泄漏，但如果数据是
        "先集中录 A、再集中录 D"这种类别分块的采集方式，某一类可能整个
        落进单一集合 —— 旧版没有这个问题只是因为用了随机划分（会泄漏）。

    mode="random":
        原来的做法，仅用于对照（会造成相邻帧泄漏）。
    """
    n = len(samples)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    idx = list(range(n))
    ratios = {"train": train_ratio, "val": val_ratio,
              "test": max(0.0, 1.0 - train_ratio - val_ratio)}

    if mode == "random":
        import random
        rnd = random.Random(seed)
        rnd.shuffle(idx)
        n_tr = int(n * train_ratio)
        n_va = int(n * val_ratio)
        return {"train": idx[:n_tr], "val": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}

    order = sorted(idx, key=lambda i: samples[i]["t_anchor"])

    if mode == "time_block":
        n_tr = int(n * train_ratio)
        n_va = int(n * val_ratio)
        out = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}
        if boundary_gap > 0:
            for k in ("train", "val", "test"):
                out[k] = out[k][boundary_gap:-boundary_gap] if len(out[k]) > 2 * boundary_gap else out[k]
        return out

    if mode == "by_session":
        # ★ 2026-10-16（用户："验证 macro-F1 0.72，真实测试 0.56，差距大，
        #   建议按会话/局划分，不要按帧随机分"）：
        #   同一个会话（或同一局）里的画面高度相关 —— 相邻样本的胶片条窗口甚至重叠。
        #   在会话内部切分，验证集和训练集就是同一局的邻居，val 必然虚高。
        #   这里把"整段会话 / 整局"当成划分的最小单位，绝不切开。
        groups: Dict[str, List[int]] = {}
        for i in idx:
            g = samples[i].get("_root") or samples[i].get("session") or "?"
            groups.setdefault(str(g), []).append(i)
        n_sess = len(groups)
        if n_sess < 3:
            # 只有一个会话时退化成"按局"：两次按键间隔超过 gap_s 就认为是新的一局
            #   （死亡后重新开局、切菜单都会造成这种空档）
            gap_s = max(5.0, 2.0 * float(segment_seconds))
            groups, cur, prev = {}, [], None
            for i in order:
                t = float(samples[i]["t_anchor"])
                if prev is not None and (t - prev) > gap_s:
                    groups["局%d" % (len(groups) + 1)] = cur
                    cur = []
                cur.append(i)
                prev = t
            if cur:
                groups["局%d" % (len(groups) + 1)] = cur
            print(f"[split] 只有 {n_sess} 个会话 -> 按【局】划分："
                  f"间隔 > {gap_s:.0f}s 算新的一局，共 {len(groups)} 局")
        else:
            print(f"[split] 按【会话】划分：共 {n_sess} 个会话，整个会话一起进 train/val/test")
        if len(groups) < 3:
            print(f"[split] [警告] 只有 {len(groups)} 组（会话/局），没法分三份 —— "
                  f"退回 time_balanced（会低估误差！建议多采几局/几个会话）")
            mode = "time_balanced"          # 下面走原来的逻辑
        else:
            # 整组分配：按组大小从大到小，每次丢给"离目标还差最多"的那个集合
            targets = {k: max(ratios[k] * n, 1.0) for k in ("train", "val", "test")}
            out = {"train": [], "val": [], "test": []}
            for _name, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
                k = min(out, key=lambda kk: (len(out[kk]) - targets[kk]) / targets[kk])
                out[k] += g
            for k in out:
                out[k] = sorted(out[k])
            print("[split] 各组大小: %s  ->  train %d / val %d / test %d"
                  % ("、".join("%s:%d" % (nm, len(g)) for nm, g in
                               sorted(groups.items(), key=lambda kv: -len(kv[1]))),
                     len(out["train"]), len(out["val"]), len(out["test"])))
            if boundary_gap > 0:
                pass                        # 整组划分本来就不相邻，不需要再丢边界样本
            return out

    if mode != "time_balanced":
        raise ValueError(f"未知 mode: {mode}")

    # ---------- 切段 + 整段贪心分配 ----------
    labels_all = sorted({s["label"] for s in samples})
    total_by_c = Counter(s["label"] for s in samples)
    t_first = samples[order[0]]["t_anchor"]
    t_last = samples[order[-1]]["t_anchor"]
    span = max(t_last - t_first, 1e-6)

    def assign(n_seg: int) -> Dict[str, List[int]]:
        seg = span / n_seg
        segments: Dict[int, List[int]] = {}
        for i in order:
            s = min(n_seg - 1, int((samples[i]["t_anchor"] - t_first) / seg))
            segments.setdefault(s, []).append(i)
        budget = {k: ratios[k] * n for k in ratios}
        target = {k: {c: ratios[k] * total_by_c[c] for c in labels_all} for k in ratios}
        cur = {k: Counter() for k in ratios}
        out = {k: [] for k in ratios}
        for s in sorted(segments):
            cnt = Counter(samples[i]["label"] for i in segments[s])
            size = len(segments[s])
            best_k, best_score = None, -1e18
            for k in ratios:
                if budget[k] <= 0 or len(out[k]) >= budget[k] + size:
                    continue
                # 这一段能补上多少"类别缺口"，得分就多高
                score = 0.0
                for c in labels_all:
                    if cnt.get(c, 0) == 0:
                        continue
                    want = target[k][c] - cur[k][c]
                    score += cnt[c] * want / max(target[k][c], 1.0)
                over = len(out[k]) + size - budget[k]
                if over > 0:                       # 超出配额要惩罚
                    score -= 5.0 * over
                if score > best_score:
                    best_k, best_score = k, score
            if best_k is None:                     # 兜底：给剩余空间最大的集合
                best_k = max(ratios, key=lambda k: budget[k] - len(out[k]))
            out[best_k].extend(segments[s])
            cur[best_k].update(cnt)
        for k in out:
            out[k].sort()
        return out

    base = int(n_segments) if n_segments else max(12, min(4000, int(span / float(segment_seconds))))
    result = assign(min(4000, base))
    # 如果还有集合缺类别，就自动把时间段切细再试（段越细，类别越容易被摊到各集合）
    for factor in (2, 4, 8, 16):
        if all(any(samples[i]["label"] == c for i in result[k])
               for k in result for c in labels_all):
            break
        result = assign(min(4000, base * factor))
    return result
