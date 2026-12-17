# v1-foundations：前期调研、机制验证与数据审计

> 日期：2026-12-11

## 内容

| 文件 | 说明 |
|---|---|
| `docs/00_前期成果总结与下一阶段目标.md` | 组会纪要、PIRNet/AIRPNet/DeepMIH/UDH 梳理、下一阶段目标 |
| `docs/01_前沿主干调研与适配性验证.md` | 2024–2026 候选主干（WIN/CrosInv/SMILESNet/InvCISD/DirMamba/HiGLR 等）+ 适配性评分 + 机制探针 |
| `docs/02_数据集审计与载体实验与顶刊方案.md` | 数据集审计、频带统计、顶刊目标、实验矩阵 |
| `probes/mininn.py` | mini 可逆隐藏网络（Haar DWT + 仿射耦合），所有探针的基础 |
| `probes/run_probes.py` | 探针 1–4：扰动传导、频带敏感度、算子转移、载体条件 |
| `probes/probe_transfer.py` | 退化-复原转移实验 |
| `probes/probe_ab.py` | base vs robust（扰动增广）A/B |
| `probes/train_hide.py` / `train_robust.py` | 两组隐藏网络的训练脚本 |
| `probes/band_stats.py` / `dataset_stats.py` | 数据集频带与分辨率统计 |
| `probes/out/` | 上述实验的 JSON / 图 / checkpoint |

## 核心结果

- 载体扰动 0.02–0.36 dB → 秘密图掉 0.7–5 dB（放大 **14–29×**）；
- 等能量扰动：LH 3.05 / HL 2.00 / LL 0.88 / HH 0.48 dB → 秘密在**中频**；
- 通用算子（高斯/中值/锐化/降采样）全部让秘密变差（−0.9 ~ −14.6 dB）；
- robust 增广把放大倍数从 29.5× 降到 10.9×（鲁棒性与敏感性对立）。

## 运行

~~~bash
cd v1-foundations/probes
python run_probes.py        # 先训练再跑四个探针（CPU 约 8 分钟）
python probe_ab.py          # base vs robust 对比
~~~

数据路径在脚本顶部，按本机修改。