# AIPRnet-Research-dsh

> 隐写域隐私保护图像复原（Privacy-Preserving Image Restoration in Steganographic Domain）研究仓库
> 目标：在 AIRPNet（TPAMI 2026）基础上做出可投 TPAMI 的后续工作

> 本仓库是独立研究快照（按版本沉淀）；已按 CFR-Diff 的目录与命名规范并入主项目：[gitee.com/luoluohi/cfr-diff](https://gitee.com/luoluohi/cfr-diff)（`CFR-Diff/docs/cover_selection.md`、`CFR-Diff/probes/`）。

本仓库以**版本快照**的方式沉淀每次阶段性成果。每个版本目录自包含 `docs/`（结论报告）、`code/`（可复用模块）、`probes/`（实验脚本与 `out/` 结果）。

---

## 版本索引

| 版本 | 目录 | 主题 | 关键产出 |
|---|---|---|---|
| **v1** | [`v1-foundations/`](v1-foundations/) | 前期调研 + 机制验证 + 数据审计 | 四篇论文梳理；10 个候选主干评估；机制探针（误差放大 14–29×、秘密藏在中频、算子转移失效）；数据集与频带统计 |
| **v2** | [`v2-cover-studies/`](v2-cover-studies/) | 载体选择、生成可行性、代理打分 | 载体方差分解（cover 占 32%）；10 种选择策略；试藏；直接生成上传图 5 组失败实验；代理复原打分（τ=0.79）；`selection.py` 选择器 |

---

## 核心发现（截至 v2）

| 结论 | 数字 |
|---|---|
| 载体扰动会放大传导到秘密图 | 14–29× |
| 秘密主要藏在中频 LH/HL，不是最高频 | LH 3.05 / HL 2.00 / HH 0.48 dB |
| 载体身份解释的方差 | 32%（secret 63%，交互 5%） |
| 全局最优载体池 / 试藏（恒等口径） | +1.78 / +1.98 dB |
| 试藏（经过正常复原后） | +1.10 dB（oracle +1.24） |
| 排序一致性 τ（恒等 / 代理 vs 真实复原） | 0.664 / **0.790** |
| 直接生成上传图（冻结 / 联合 / AE） | 20.9 / 25.5 / 18.6 dB，均输给真实载体 29.6 |

一句话：**载体是最便宜的增益（+1~1.5 dB），但不能跳过可逆性；生成/优化上传图在冻结框架下会退化成对抗样本，必须联合训练 + 强生成先验。**

---

## 目录约定

~~~
v1-foundations/
  docs/        00-02 报告
  code/        data.py（四种退化）、metrics.py（PSNR/SSIM）
  probes/      mininn.py（mini 可逆隐藏网络）+ 机制探针 + out/ 结果
v2-cover-studies/
  docs/        03-06 报告
  code/        selection.py（载体选择器）+ data/metrics 副本
  probes/      载体矩阵、生成/优化、复原器、代理打分 + out/ 结果
~~~

## 复现

- 环境：Python 3.10+，PyTorch（CPU 即可跑全部探针），numpy / scipy / matplotlib / Pillow；
- 数据：DIV2K（800 训 / 100 测）、COCO valid 5000、ImageNet train 8000，**未随仓库分发**；
- 脚本里的数据集路径为 `D:\research\CV\智库数据集`，请按本机情况修改；
- 快速验证：`python v2-cover-studies/code/selection.py`（约 20 秒，需先有 `v2-cover-studies/probes/out/ckpt_div2k.pt`，仓库已附带）；
- 从头训练 mini INN：`python v2-cover-studies/probes/train_div2k.py`（CPU 约 15 分钟）。

## 下一步（v3 计划）

1. 复现 AIRPNet（DIV2K 1024² / COCO 256²）；
2. 在真实 AIH+ASR 上重跑载体选择（τ、试藏收益）；
3. AIH → WIN 式确定性隐藏；ASR → DirMamba-lite / HiGLR-lite；
4. 扩散生成 cover + 试藏组合；对抗提取训练。

## 说明

- 引用的论文原文与提取文本不随仓库分发，见各版本 `docs/` 中的引用；
- 所有实验基于 CPU 上的 mini 模型，结论用于**机制验证与排序**，不代表最终性能；
- License：MIT（代码），文档 CC BY 4.0。
