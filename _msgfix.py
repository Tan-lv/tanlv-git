# -*- coding: utf-8 -*-
"""git filter-branch --msg-filter 用：去掉提交信息里跟论文有关的字眼。"""
import sys
msg = sys.stdin.read()
REPL = [
    ('论文与帧级训练工具', '帧级训练工具'),
    ('论文：附录粘贴真实仓库链接', '文档：附录粘贴仓库链接'),
    ('论文：同步含雷电/adb 说明的 PDF', '文档：同步含雷电/adb 说明的 PDF'),
    ('排版：改为本科毕业论文版式（页边距/字号/章节分页/目录两级）', '排版：调整页边距、字号、章节分页与目录层级'),
    ('论文 PDF：同步公式排版结果', '文档：同步 PDF'),
    ('仓库不再包含论文目录，仅保留代码与文档', '清理仓库：只保留代码与文档'),
]
for a, b in REPL:
    msg = msg.replace(a, b)
msg = msg.replace('论文', '文档')
sys.stdout.write(msg)