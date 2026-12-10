# -*- coding: utf-8 -*-
"""本地训练入口 —— 在 PyCharm 里直接运行（Run）就能训练，不用配 PYTHONPATH。

    python 4_训练.py --dry-run                # 只看这次会用到哪些会话、输出到哪，不训练
    python 4_训练.py                          # 默认：dataset/ 下所有会话
    python 4_训练.py --session dataset/xxx    # 只练指定的会话（可以给多个）
    python 4_训练.py --out runs/exp03 --epochs 80 --speed-balance 0.5

★ 换训练数据：改下面 DATA_DIRS。默认 "auto" = dataset/ 下所有会话（新采的数据自动进来，
  不用每次手改路径）。想只练某几个会话就写成路径列表，或命令行 --session。

★ 类别（A/D/N/Q/S/W）**不在这里配**：trainer 直接从数据里读，数据里有哪几类就训哪几类。
  所以以后再加动作键（比如这次的 Q）也只要采集时按到就行，这里一个字都不用改。

真正的训练实现在 core/trainer.py，
这里只负责：① 把 gamer_ai/ 加进 sys.path；② 给 --sessions/--out 补默认值。

训练完的产物在 --out 目录下：
    best.pt / best.pt            模型权重
    model_meta.json              部署所需参数（6_自动玩.py 读这个）
    metrics.json / history.csv   指标与逐轮记录
    log.txt / curves.png         训练日志与曲线
之后用 5_评估.py 做详细评估，或者 6_自动玩.py --dry-run 空跑看实时预测。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ==============================================================================
#  ★★★  训练数据来源  ★★★
# ------------------------------------------------------------------------------
#  "auto"（默认） = dataset/ 下**所有**会话。
#      ★ 2026-10-10 改成默认：转横屏时旧的会话清单已清空，写死路径每次都要手改，
#        改成 auto 之后新采的数据自动进训练集，不会漏。
#      · 自动跳过名字以 _ 或 . 开头的目录（例如 _selftest 自检产物）；
#      · 0 个样本的空会话会被跳过（只建了目录没采到东西的那种）；
#      · 支持子目录（dataset\迭代数据\正确操作 这类会自动展开）。
#
#  字符串          = 只练这一个。可以写绝对路径、相对路径，或者**只写会话名**
#                    （DATA_DIRS = "20261011_204728" 会自动去 dataset\ 下找）。
#  None            = 只挑 dataset/ 里最近修改的那一个会话（老行为，一般不用）。
#
#  路径列表         = 只练列出的那些，可以写绝对路径，也可以写上层目录：
#      DATA_DIRS = [
#          r"D:\deeplearning\make_dataset\gamer_ai\dataset\迭代数据",
#          r"D:\deeplearning\make_dataset\gamer_ai\dataset\20261010_204802",
#      ]
#
#  命令行 --session 仍然可以临时覆盖这里。
# ==============================================================================

# ==============================================================================
#  【一】换游戏：改这一行   ★★★ 用户 2026-10-15 要求 ★★★
# ------------------------------------------------------------------------------
#  这里填 games\ 下的**文件名**（不带 .py）：
#        "subway_surfers"   -> games\subway_surfers.py   地铁跑酷（当前）
#
#  以后玩别的游戏：把 games\subway_surfers.py 复制成 games\<你的游戏>.py，
#  改掉里面的 ACTION_KEYS / MARKER_KEYS（按键表）和 TRAIN（默认训练参数），
#  再把下面这行换成 <你的游戏> 即可 —— 采集 / 训练 / 部署会自动跟着换。
#
#  看有哪些游戏：python 2_采集.py --list-games
#  数据/模型仍然按"区域档案"分开存，不同游戏各用各的档案，不会串。
# ==============================================================================
GAME = "subway_surfers"


# ==============================================================================
#  【二】训练参数：直接在这儿改   ★★★ 常用参数都列出来了 ★★★
# ------------------------------------------------------------------------------
#  只写你想改的；没写的用 games\<GAME>.py 里的默认值；命令行参数优先级最高。
#  改完直接 Run，不用记命令行参数。
# ==============================================================================
TRAIN = {
    "epochs": 300,              # 训练轮数（一轮约 1.5~4 分钟，看数据量；早停会自动提前结束）
    "batch_size": 32,          # 批大小（显存不够就调小，比如 16）
    "lr": 1e-3,                # 学习率
    "weight_decay": 1e-3,      # 权重衰减（防过拟合）
    "label_smoothing": 0.05,   # 标签平滑

    # ==========================================================================
    #  ★★★ 2026-11-10：两种训练方式  ★★★
    # --------------------------------------------------------------------------
    #  "frame" = 帧级训练（新，推荐）
    #      旧做法是"每个按键 → 1 个正样本 + 在±偏移处合成若干 N"，同一条胶片条被
    #      反复榨取；短 N（3~6 帧，也就是"上下两手之间顿一下"）因为凑不出干净窗口
    #      被直接丢掉 —— 这就是模型对短停顿反应差的根因。
    #      新做法先把整局重组成**连续时间轴**，给每一帧一个唯一标签，再按帧采样：
    #        · 动作正样本 = 事件决策帧 c = 按键时刻 - d
    #        · N 样本     = 只在 N 候选段里采；短段整段都采（自然过采样），长段限流
    #        · ignore 帧  = 不采，但它照样出现在窗口里当上下文
    #      划分自动改成**按会话**（同一局不跨训练/验证/测试），不会泄漏。
    #  "event" = 按键级训练（旧的）
    #      留着复现老模型用。它下面的 anim_neg_ms / approach_neg_ms / n_as_anchor
    #      / split_mode / end_offset 全都会被 frame 模式自动忽略。
    "label_mode": "frame",
    # ---- 帧级模式的两个关键参数（一般不用动）----
    #  frame_d_ms：反应延迟。决策帧 = 按键时刻 - 这里。**必须和部署端一致**，
    #     否则等于换了考卷（和 event 模式的 end_offset 是同一个东西，默认 200ms）。
    "frame_d_ms": 200,
    #  frame_b_ms / frame_t_act_ms / frame_ln_ms：责任区边界缓冲、动作影响长度、
    #     硬 N 最短长度（默认 67 / 67 / 100 ms）。比 frame_ln_ms 还短的 N 段不造样本，
    #     但它的画面仍然会出现在别人的窗口里当上下文。
    # ---- 帧差通道（强烈建议开）----
    #  在 3K 个图像通道之外再喂 2 个运动量通道：
    #    |gray[-1]-gray[-3]| ≈ 67ms 的位移量、|gray[-1]-gray[0]| ≈ 167ms 的位移量。
    #  实测：把 6 帧全换成同一帧，事件召回从 86.7% 掉到 64.0% -> 模型很依赖运动。
    #  这 2 个通道把运动**显式**喂进去，几乎不增加算力。关掉就写 False。
    "diff_channels": True,

    # ==========================================================================
    #  下面这些只对【event 旧模式】有效，frame 模式会自动忽略
    # ==========================================================================
    # ---- 怎么把数据切成 训练/验证/测试 ----
    #   "by_session"    ：整个会话一起分（最严格，不会有同局相邻帧泄漏）；
    #                     但只有 3 个会话时 = 训练集只拿到 1 个会话，
    #                     Q 类 25 个样本里 22 个落在别的会话 -> train 只剩 1 个 -> 被剔除。
    #   "time_balanced" ：（现在用这个）先把时间轴切成 ~15 秒的段，整段为单位分配，
    #                     段内相邻帧不会跨集合；七个类（A/W/S/D/Q/G/N）三个集合里都有。
    #   代价：同一局的不同时间段分别在训练/验证里，指标会比真实略乐观一点点。
    "split_mode": "time_balanced",
    # ---- 正样本窗口的"提前量"（要求 2/4：让动作准时落地，而不是总是慢半拍）----
    #   一个样本一共录了 35~37 帧，排列是：
    #     帧 0-11   更早
    #     帧 12-17  正样本窗口的紧邻前一段（"障碍还远"的 N，偏移 -250ms）
    #     帧 18-23  ★按键那一刻的 6 帧（原来的正样本，end_offset = 0）
    #     帧 24-34  按键之后的换道动画（"别再按"的 N，偏移 +250/+300/+350ms）
    #   end_offset = N 表示：正样本窗口**结束在按键前 N 毫秒**。
    #     0   = 原来的做法，模型被训练成"按键的那一刻输出动作"
    #     100 = 提前 3 帧（你要求的 2~3 帧）
    #   为什么要提前：实测从"模型出结果"到"角色真的动"要 230~270ms
    #   （adb input swipe 每条 ~190ms + 抓帧/推理 ~60ms）。不提前，它就总是慢半拍。
    #   ★ 别猜，用 tools\测量时机.py 量（160 个样本，20261105）：
    #       链路延迟实测 316ms：抓帧 35(printwindow) + 推理 31 + adb input swipe 到
    #       手指真正按下约 250（Android 每次都要起一个 Java 进程）。
    #       旧模型（end_offset=0）出手点 -148ms -> 落地 +168ms（慢半拍，就是你感觉的）
    #       旧模型（end_offset=102）出手点 -204ms -> 落地仍 +112ms
    #   ★ 2026-11-05 按你的要求改成 **200ms（6 帧）**：出手点约 -272ms
    #       -> 落地约 +44ms，基本准时。
    #   ★ 试过绕开 adb：sendevent 反而更慢（点击 275ms、滑动 564ms，模拟器里每个进程
    #     要 ~30ms），所以延迟是结构性的，只能靠提前量补。
    #   代价：看得越早，信息越少 -> A/W 召回会再降一些（102ms 时已从 0.79 掉到 0.68）。
    #     上线时用 --conf 0.5 左右把动作找回来，别用默认 0.85。
    "end_offset": 200,
    # ---- A/D 左右镜像（要求 3：A、D 不要随意翻转，两份数据互为镜像）----
    #   每个 A/D 样本有一半概率水平翻转，并把标签 A<->D 对调。
    #   -> A/D 样本量实际翻倍 + 强制左右对称，治"A 灵 D 钝"或某一侧偏少。
    #   只作用于训练集；验证/测试不翻（否则指标不可比）。
    #   pgm 里有文字的画面（G 的复活弹窗）不翻，代码里只对 A/D 生效。
    "mirror_ad": 0.5,
    # W(跳)/S(滚)/G(复活)/Q：**翻转但标签不变**，纯增数据。
    #   G 的弹窗里虽然有文字，但区分它靠的是大白框+蓝钥匙+头像，不是文字笔画；
    #   而且 G 只有 35 个样本，翻一倍对稀有类收益更大。
    #   N 不翻（占训练集一半，纯浪费）；A/D 见上面的 mirror_ad（要互换标签）。
    "mirror_keep": 0.5,
    # ---- 类别不平衡：地铁跑酷踩过的坑就在这儿 ----
    "class_weight_max": 5.0,   # 类别权重上限。0 = 不截断（曾把稀有类权重放大到 218，模型练崩）
    "min_train_samples": 10,   # 训练集里少于这么多个样本的类别直接不参与训练（剔除稀有类）
    # ---- 合成 N 负样本的占比（★ 自动按比例封顶）----
    #   负样本 = 从每个按键样本的胶片条里合成的"换道动画中 / 障碍还远"，标签是 N。
    #   它们会随数据集线性膨胀（上次占到训练条目的 71%），太多会：训练变慢 + 模型变怂。
    #   0.5 = 负样本最多是正样本的一半（N 占训练集 ≤ 33%）
    #   1.0 = 负样本 ≤ 正样本（N ≤ 50%，默认）
    #   0   = 不限（不推荐）
    # ★ 2026-11-04：从 0.3 改成 1.0。0.3 会砍掉 83% 的负样本（2983 -> 505），
    #   其中"换道动画中"这类（治 AA/DD 误判的关键）只剩约 155 个 ->
    #   模型在动画期间仍会预测 A/D。想更保守可以试 1.5。
    "neg_ratio": 1.0,
    # ---- 「换道动画中」负样本的取样时刻（按键之后多少毫秒，标签记成 N）----
    #   一个样本一共录了 35~37 帧（-800ms ~ +360ms），排列是：
    #       帧 0-11   按键前更早（"还没到，别动"）
    #       帧 12-17  按键前那 6 帧的紧邻前一段（= "障碍还远" 负样本，偏移 -250）
    #       帧 18-23  ★按键那一刻的 6 帧 = 模型真正吃的 A 类输入（-189 ~ -1ms）
    #       帧 24-34  按键之后的换道动画段（"已经按过了，别再按"）
    #   窗口长 6 帧 = 167ms，所以偏移 < 167ms 时，N 窗口必然包含"按键那一刻"的帧 ——
    #   同一批像素被标成 A 和 N 两种答案，纯噪声。实测重叠率：
    #       +100 -> 起点 -103ms，平均 3.3 帧在按键前，**100% 样本有重叠**
    #       +150 -> 起点  -54ms，平均 2.0 帧，100% 有重叠
    #       +200 -> 起点   -2ms，平均 0.6 帧，55% 有重叠
    #       +250 -> 起点  +46ms，0 帧，只有 4% 沾到
    #       +300 -> 起点  +98ms，0 帧，干净
    #       +350 -> 起点 +141ms，0 帧，完全干净
    #   所以从 250 起才是干净的 N（这就是"取按键窗口之后那一段当 N"的做法）。
    #   另外：按键后可用窗口实测 中位 353ms / p10 337 / p90 368 / 最大 379，
    #     所以 350 只有约 60% 的样本够长，取不到的会被逐样本自动跳过（不会报错、不会全灭）。
    #   ★ 那 +0~250ms 这段谁来管？靠 6_自动玩.py 的同方向锁定（默认 400ms）——
    #     那几帧画面上还看不出"已经在换道"，靠图像判不出来，只能靠时间锁。
    #   想更狠可以加 --neg-ratio 2.0 --anim-share 0.8 再练一版对比。
    # ★ 2026-11-08（用户："W 后很快按 S，中间的 N 全被丢掉了"）：
    #   加了 80 / 150 两个**早期**偏移，专门覆盖"按完一个动作、马上又要按下一个"
    #   之间那段短暂停顿。配合"逐个偏移判断"，只要下一次按键不在那个时刻附近，
    #   这个偏移就会生成 N 样本 —— 模型才学得到"过一会儿"那一下。
    #   250/300/350 仍负责"动画中别重复按同一个方向"。
    "anim_neg_ms": "80,150,250,300,350",
    # 逐偏移判断时，N 窗口结束时刻要离下一次按键的"决策时刻"至少这么远（毫秒）
    "anim_gate_margin_ms": 120,
    # 「障碍还远」负样本（按键之前的 N）。★ end_offset 改成 200 后必须一起往前提：
    #   正样本窗口现在覆盖 [-367, -200]，原来 -250 的负样本窗口 [-417,-250] 会和它重叠 117ms。
    #   规则：偏移 <= -(end_offset + 167) = -367。取 -400/-500/-600 是干净的。
    "approach_neg_ms": "-400,-500,-600",
    # ★ 2026-11-05（要求）：N 按键也当负样本锚点 —— N 也和 AWSD 一样，
    #   "按下那一刻"是正样本，"周围那几个窗口"也生成 N 样本。
    #   实现上分两趟算，N 派生的只填补空余名额，不会挤掉治 AA/DD 的动画负样本。
    "n_as_anchor": True,
    # ---- 数据来源权重（新旧数据混着练时用）----
    #   写法："20261011_204728=1.0,迭代数据=2.0"   键 = 会话名/路径片段，值 = 权重
    "source_weight": None,
    # ---- 挑最优 / 早停 ----
    "select_metric": "macro_f1",   # 用哪个指标挑 best.pt：macro_f1 或 acc
    "patience": 20,                # 连续多少轮没提升就停
    # 下面这个一般不用改
    "img_size": 224,
}

# ==============================================================================
#  ★★★  哪些样本**不要**参与"合成 N 负样本"  ★★★
# ------------------------------------------------------------------------------
#  迭代采集的两种样本性质完全不同：
#    · 正确操作会话：模型自己在跑的时候顺手存的，前后帧都是正常跑图，
#      可以照旧合成"换道动画中 / 障碍还远"的 N 负样本。
#    · 碰撞操作会话：你在 8_标注界面.py 里**从撞车那一刻挑帧标的**，
#      它前后那些帧全是撞车 / 被警察追的画面 —— 当成"此刻该不动"的 N
#      是**标签噪声**（用户 2026-09-24 提出）。这类样本只当正样本用。
#
#  默认按「会话名」+「样本 kind」两路排除，一般不用改。
# ==============================================================================
NO_SYNTH_NEG_SESSIONS = ["碰撞操作"]     # 会话名（dataset\迭代数据\碰撞操作）
NO_SYNTH_NEG_KINDS = ["relabel"]         # 8_标注界面.py 人工挑帧写样本时的 kind


#  "auto" = dataset/ 下所有会话（见上面说明）。想只练特定几个会话就换成路径列表。
#
#  ★ 2026-10-15 结构整理：现役数据搬进了**区域档案**
#     -> gamer_ai\profiles\cs01\dataset\20261011_204728
#     · 只要当前区域档案还在（自检拉框保存时会自动设），这行用不上：数据直接取档案的 dataset\；
#     · 这行是"档案指针没了"时的兜底，所以写档案里的目录（会自动展开成里面的会话）。
DATA_DIRS = r"profiles\cs01\dataset"


# ★ 2026-10-15 结构整理：下面这套「会话解析/展开」逻辑搬到了 core/sessions.py，
#   因为 5_评估.py 也要用同一套（它以前不会展开档案的 dataset\，直接报错）。
from core.sessions import (as_data_list, count_samples, expand_sessions,  # noqa: E402
                                list_sessions, newest_session, resolve_data_path)


def train_params_to_argv(params: dict) -> list:
    """把 TRAIN 字典变成 trainer 的命令行参数。

        {"epochs": 60, "lr": 1e-3}  ->  ["--epochs", "60", "--lr", "0.001"]
        {"amp": True}               ->  ["--amp"]
        {"amp": False}              ->  ["--no-amp"]
        None 的项直接跳过（= 用默认值）

    ★ 2026-10-15（用户要求"训练参数直接在 py 里改"）：写参数名就行，
      不用记命令行写法；没写的项不会传，交给 games/<游戏>.py 的默认值。
    """
    out = []
    for k, v in (params or {}).items():
        if v is None:
            continue
        flag = "--" + str(k).replace("_", "-")
        if isinstance(v, bool):
            out.append(flag if v else "--" + str(k).replace("_", "-").replace("--", "--no-", 1))
        else:
            sv = str(v)
            # ★ 2026-11-05：负数值（如 approach_neg_ms 的 "-400,-500,-600"）如果分开写，
            #   argparse 会把它当成一个选项名，报 "expected one argument"。
            #   必须用 --flag=value 的形式。
            if sv.startswith("-"):
                out.append("%s=%s" % (flag, sv))
            else:
                out += [flag, sv]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--session", nargs="+", default=None,
                    help="数据集会话目录，可以给多个（新旧数据混着练也支持）；"
                         "不给就用 dataset/ 里最新的一个")
    ap.add_argument("--root", default="dataset", help="数据集根目录，默认 dataset")
    ap.add_argument("--profile", default=None,
                    help="区域档案名：数据取 gamer_ai/profiles/<名字>/dataset/，"
                         "模型默认也存到该档案的 runs/ 下。不给就用当前档案")
    ap.add_argument("--dry-run", action="store_true",
                    help="只打印这次会用到哪些会话、输出到哪，不真的开始训练")
    ap.add_argument("--path", dest="path_hint", default=None,
                    help="也可以用它指定：区域档案目录（含 profile.json）/ 档案名 / 会话目录；"
                         "不给就用当前区域档案")
    args, rest = ap.parse_known_args()

    # ★ 2026-10-15 区域档案：--profile 给定时，数据固定用这个档案的 dataset/，
    #   模型默认也落到这个档案的 runs/ 下 —— 一块区域的数据和模型配套放在一起。
    from core import profiles as P
    #   位置参数 path：档案目录 / 档案名 / 会话目录，三种都能吃
    # ★ 2026-10-16：原来用位置参数 nargs="?" 收路径，结果 "--epochs 1" 里的 "1"
    #   会被 argparse 当成路径（未知选项的值被位置参数吃掉）→ 报"看不懂这个路径：1"。
    #   现在两条路：① --path xxx 显式给；② 自己扫 argv，只认**真的存在**的档案目录/档案名/会话目录。
    _path = getattr(args, "path_hint", None)
    if _path is None:
        for _a in list(rest):
            if _a.startswith("-"):
                continue
            if os.path.isdir(_a) and (os.path.isfile(os.path.join(_a, "profile.json"))
                                      or os.path.isfile(os.path.join(_a, "meta.jsonl"))):
                _path = _a
            else:
                try:
                    if P.exists(P.sanitize(_a)):
                        _path = _a
                except Exception:
                    pass
            if _path:
                rest = [x for x in rest if x != _path]
                break
    if _path:
        if os.path.isdir(_path) and os.path.isfile(os.path.join(_path, "profile.json")):
            args.profile = os.path.basename(os.path.abspath(_path).rstrip("\\/"))
            print("[路径] %s -> 区域档案 %s" % (_path, args.profile))
        elif os.path.isdir(_path) and os.path.isfile(os.path.join(_path, "meta.jsonl")):
            args.session = [os.path.abspath(_path)]
            print("[路径] %s -> 会话目录" % _path)
        elif P.exists(P.sanitize(_path)):
            args.profile = P.sanitize(_path)
            print("[路径] %s -> 区域档案 %s" % (_path, args.profile))
        else:
            _names = "、".join(x.get("name") for x in P.list_profiles()) or "（还没有档案）"
            raise SystemExit("[路径] 看不懂这个路径：%s\n       可以是区域档案目录 / 档案名 / "
                             "会话目录。现有档案：%s" % (_path, _names))
    prof = P.resolve(args.profile)

    # 数据来源优先级： 命令行 --session（你当场指定，最高） >  --profile 的 dataset/
    #                   >  DATA_DIRS  >  只挑最近一个
    #   ★ 输出目录只要给了 --profile 就落在档案的 runs/ 下（数据怎么来的不影响归属）。
    # ★ 归一化：字符串=单个路径、"auto"=全都要、列表=多个（见 as_data_list）
    spec = as_data_list(DATA_DIRS)
    auto_mode = (not args.session and not prof and spec == "auto")
    if prof:
        print("[档案] %s" % P.describe(prof))
        print("       模型目录：%s" % P.runs_root(prof))
    if args.session:
        sessions = list(args.session)
        if prof:
            print("       （数据用你 --session 指定的，不看档案的 dataset/）")
    elif prof:
        sessions = [P.dataset_root(prof)]
        print("       数据目录：%s" % sessions[0])
        # ★ 2026-10-15：AI 自己跑出来的「迭代数据」跟着模型走（runs/<模型>/迭代数据/），
        #   训练时自动一起收进来 —— 不用手动往 DATA_DIRS 里加路径。
        _runs = P.runs_root(prof)
        _iters = []
        if os.path.isdir(_runs):
            for _d in sorted(os.listdir(_runs)):
                _it = os.path.join(_runs, _d, "迭代数据")
                if os.path.isdir(_it):
                    _iters.append(_it)
        if _iters:
            sessions += _iters
            print("       迭代数据：%s"
                  % "、".join(os.path.basename(os.path.dirname(x)) for x in _iters))
    elif auto_mode:
        sessions = [args.root]          # 直接把 dataset/ 交给 expand_sessions 递归展开
    elif spec:
        sessions = list(spec)
    else:
        sessions = [newest_session(args.root)]
    # PyCharm 的 Working directory 不一定对：相对路径按 gamer_ai/ 解析，
    # 只写会话名的（"20261011_204728"）会去 dataset\ 下找
    raw = [os.path.abspath(resolve_data_path(s, args.root)) for s in sessions]
    # ★ 上层目录自动展开成里面的会话（写 dataset\迭代数据 也能用了）
    sessions, bad = expand_sessions(raw)
    if bad:
        print()
        for s in bad:
            print(f"[错误] 这里既不是会话、里面也没找到会话：{s}")
        print("       可用的会话（把路径抄到文件顶部的 DATA_DIRS 即可）：")
        for q in list_sessions(args.root):
            print(f"         {q}   ({count_samples(q)} 个样本)")
        print("\n       也可以在代码里写 DATA_DIRS = \"auto\"（用 dataset/ 下所有会话），")
        print("       或者写档案里的目录，例如 DATA_DIRS = r\"profiles\\cs01\\dataset\"；")
        print("       命令行也行：python 4_训练.py --profile cs01")
        return 1
    # auto 模式下剔掉 0 样本的空会话（例如只建了目录没采到东西）—— 它们只会让训练日志多一行 0
    if auto_mode:
        empty = [s for s in sessions if count_samples(s) == 0]
        if empty:
            print(f"[数据] 跳过 {len(empty)} 个空会话："
                  + "、".join(os.path.basename(s) for s in empty))
        sessions = [s for s in sessions if count_samples(s) > 0]
    if not sessions:
        print("\n[错误] dataset/ 下没有任何带样本的会话，请先用 2_采集.py 采集数据。")
        return 1
    print(f"[数据] 找到 {len(sessions)} 个会话：")
    for s in sessions:
        n = count_samples(s)
        print(f"         {s}   ({n} 个样本)" + ("   ← 空的，先跑 8_标注界面.py 挑帧" if n == 0 else ""))
    if not any(count_samples(s) for s in sessions):
        print("\n[错误] 这些会话里一个样本都没有，没什么可训的。")
        return 1

    # 没给 --out 就自动取名 runs/<会话名>_<时间>
    out = None
    for i, a in enumerate(rest):
        if a == "--out" and i + 1 < len(rest):
            out = rest[i + 1]
        elif a.startswith("--out="):
            out = a.split("=", 1)[1]
    if out is None:
        if len(sessions) == 1:
            name = os.path.basename(os.path.abspath(sessions[0].rstrip("\\/")))
        else:
            name = "%d个会话" % len(sessions)
        if prof:
            name = prof                      # 档案里的模型统一叫 <档案名>_<时间>
        if prof:
            out = os.path.join(P.runs_root(prof), f"{name}_{time.strftime('%Y%m%d_%H%M')}")
        else:
            out = os.path.join("runs", f"{name}_{time.strftime('%Y%m%d_%H%M')}")
    if not os.path.isabs(out):
        out = os.path.join(HERE, out)

    # ★ 2026-10-15：把【一】GAME 和【二】TRAIN 起作用。
    #   优先级（后者覆盖前者）：games/<游戏>.py 的 TRAIN  <  本文件的 TRAIN  <  命令行
    from core import gamecfg as _G
    _game = _G.load(GAME)
    print("[游戏] %s" % _G.describe(_game))
    _game_train = dict((_game or {}).get("TRAIN") or {})
    # 合并成一份：游戏文件打底 -> 本文件 TRAIN 覆盖（只覆盖你写了的项）-> 生成参数
    _merged = {**_game_train, **{k: v for k, v in TRAIN.items() if v is not None}}
    _params_argv = train_params_to_argv(_merged)
    # 命令行里写的同名参数优先级最高 —— 打印时必须体现出来，否则你会以为没生效
    #（真正的 argv 里它们排在最后，argparse 取最后一个值，所以确实生效）
    _cli = {}
    for _i, _a in enumerate(rest):
        if _a.startswith("--") and _i + 1 < len(rest) and not rest[_i + 1].startswith("--"):
            _cli[_a[2:].replace("-", "_")] = rest[_i + 1]
    _eff = {**_merged, **_cli}
    _shown = ["%s=%s" % (k, _eff[k]) for k in
              ("epochs", "batch_size", "lr", "class_weight_max", "min_train_samples")
              if k in _eff]
    _from_cli = [k for k in _cli if k in _eff]
    print("[训练参数] %s" % "  ".join(_shown))
    print("           来源：games\\%s.py 打底，4_训练.py 的 TRAIN 覆盖，命令行最高"
          % (_game or {}).get("_name", GAME))
    if _merged.get("source_weight"):
        print("           数据来源权重：%s" % _merged["source_weight"])
    if _from_cli:
        print("           命令行覆盖了：%s"
              % " ".join("--%s %s" % (k.replace("_", "-"), _cli[k]) for k in _from_cli))
    if args.dry_run:
        print("           完整参数（game + py，命令行会再覆盖）：%s" % " ".join(_params_argv))
    print("=" * 78)
    print("本地训练")
    print(f"  数据: {[os.path.abspath(s) for s in sessions]}")
    print(f"  输出: {os.path.abspath(out)}")
    print("=" * 78)
    if args.dry_run:
        print("[dry-run] 以上是这次训练会用到的东西，没有真的开始训练。")
        print("          确认无误就去掉 --dry-run 重跑。")
        return 0

    # 把参数拼回去，交给 core/trainer.py 的 main()
    # argv[0] 用本脚本的名字，这样 --help 里显示的是中文入口
    extra = []
    if NO_SYNTH_NEG_SESSIONS:
        extra += ["--no-synth-neg-sessions", ",".join(NO_SYNTH_NEG_SESSIONS)]
    if NO_SYNTH_NEG_KINDS:
        extra += ["--no-synth-neg-kinds", ",".join(NO_SYNTH_NEG_KINDS)]
    # ★ 2026-10-15：训练代码在 core/trainer.py 里，这里像**调用函数**一样调它
    #   （trainer.train(argv) 就是训练主流程；argv 不传就用命令行参数）。
    argv = ["--sessions", *sessions, "--out", out,
            "--game", (_game or {}).get("_name", GAME) or "",
            *_params_argv, *extra, *rest]

    from core import trainer
    try:
        return trainer.train(argv)
    except MemoryError:
        # DataLoader worker 里的 MemoryError 会在主进程重新抛出。
        # 与其丢一堆堆栈，不如直接告诉他该改哪个参数。
        print()
        print("=" * 78)
        print("[错误] 内存不足，训练被打断。")
        print("=" * 78)
        print("  原因：每个 DataLoader worker 是一个独立进程，光 import torch 就要约 600MB，")
        print("        再乘以 workers 个数；加上预取缓冲（batch_size 越大越多）和模型本身。")
        print("  8 workers + batch 64 实测要 6GB 以上，笔记本上还开着模拟器/PyCharm 就会爆。")
        print()
        print("  按顺序试这几组（越来越省内存）：")
        print("      --workers 4 --batch-size 32 --prefetch 1     约 2.9 GB   （现在的默认值）")
        print("      --workers 2 --batch-size 16 --prefetch 1     约 1.6 GB")
        print("      --workers 0 --batch-size 16                  最省，但会明显变慢")
        print()
        print("  训练前那行 [loader] 会预估内存占用，可以先照着调。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
