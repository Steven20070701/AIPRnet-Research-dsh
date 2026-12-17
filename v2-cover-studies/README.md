# v2-cover-studies：载体选择、生成可行性与代理打分

> 阶段：2026-12-11 ~ 2026-12-17

## 内容

| 文件 | 说明 |
|---|---|
| `docs/03_载体选择策略研究.md` | 文献、方差分解、10 种策略对比、容量-干扰权衡、试藏 |
| `docs/04_直接生成上传图可行性研究.md` | 5 个实验：生成/优化/AE 为何失败、可行三前提 |
| `docs/05_载体排序过复原后的漂移.md` | V2b：坏复原器下的排序漂移（后被 V2c 修正） |
| `docs/06_代理复原打分实验.md` | V2c：正常复原器 τ=0.66/0.79、试藏 +1.1 dB |
| `code/selection.py` | 可插拔载体选择器（恒等/代理/池打分） |
| `probes/carrier_study*.py` / `carrier2_*.py` | 载体矩阵构建与分析 |
| `probes/train_gen_cover.py` / `train_gen_joint.py` | 生成 cover 的冻结/联合实验 |
| `probes/opt_cover*.py` | 直接优化上传图（退化实验） |
| `probes/train_ae_baseline.py` | 纯 coverless 自编码器 baseline |
| `probes/train_restorer_v2.py` / `train_restorer_proxy.py` | 云端复原器与客户端代理 |
| `probes/v2b_restore_rank.py` / `v2c_proxy.py` | 排序迁移与代理打分实验 |
| `probes/out/` | 结果（JSON/NPZ/图/checkpoint） |

## 核心结果

| 实验 | 结果 |
|---|---|
| 载体方差占比 | 32%（secret 63%，交互 5%） |
| 最佳单特征 | LL 相似 +0.70 dB |
| 全局最优池 | +1.78 dB |
| 试藏 32 张（恒等口径） | +1.98 dB |
| 试藏 16 张（经复原） | +1.10 dB |
| τ（恒等/代理 vs 真实复原） | 0.664 / 0.790 |
| 生成 cover + 冻结隐藏器 | 20.86 dB（崩） |
| 直接优化上传图 | 14.05 dB，stego/cover 9.03（对抗） |
| 联合训练生成器+隐藏器 | 25.51 dB（真实载体 28.61） |
| 纯 coverless AE | 18.57 dB，频谱异常 |

## 运行

~~~bash
cd v2-cover-studies
python code/selection.py                  # 选择器自测
python probes/carrier2_analysis.py        # 需 probes/out/carrier2.npz（已附带）
~~~

完整重跑顺序：`train_div2k.py` → `carrier_study2.py` → `carrier2_analysis.py` / `carrier2_supp.py` → `train_gen_*.py` / `opt_cover*.py` / `train_ae_baseline.py` → `train_restorer_*.py` → `v2c_proxy.py`。