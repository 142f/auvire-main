# 创新点3（F5b 收敛补训协议）证据链

> 本文件是仓库内**唯一**保留的实验台账。D1–D8 与 D5 原始台账已全文归档到
> `vault/90-归档/auvire-docs-20261128.zip`（含 diag_buckets / diag_boundary 脚本）。
> 历史提交与 tag：`campaign/f5b-20261125`（f48cdc2）、`delivery/2026-11-28`。

## 1 结论

从 S1 32ep 权重再训 **2 epoch、lr 2.5e-4、quality OFF**，全量 test 26,100 上
`tap@0.95` **84.43 → 85.58（+1.15）**，**0 新增参数**，训练预算 **+6.3%**。

## 2 全指标（全量 test 26,100，同切片、同解码）

| 臂 | tloss | AP@0.5 | AP@0.75 | AP@0.95 | AR@100 | AR@50 | AR@20 | AR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1（32ep，起点） | 0.06343 | 98.610 | 96.156 | **84.429** | 97.916 | 97.691 | 97.265 | 96.632 |
| +2ep @1e-4（`ft2_noq`） | 0.06364 | 98.57 | 96.00 | 85.34 | 97.99 | 97.79 | 97.40 | 96.85 |
| +2ep @1.5e-4（`ft2_noq_lr15`） | 未留档 | 98.58 | 96.05 | 85.54 | 98.04 | 97.84 | 97.45 | 96.89 |
| +2ep @2e-4（`ft2_noq_lr2`） | 0.06389 | 98.54 | 96.07 | 85.55 | 98.06 | 97.87 | 97.49 | 96.90 |
| **+2ep @2.5e-4（`ft2_noq_lr25`）** | 未留档 | 98.53 | 96.03 | **85.58** | **98.08** | **97.88** | **97.49** | **96.87** |

相对 S1：AP@0.5 −0.08 / AP@0.75 −0.13（阈值 0.3）｜AR 四档全升｜tloss +0.73%（阈值 2%）。
三个 lr 点连续过线（+1.11 / +1.12 / +1.15，均值 +1.13）。

## 3 上游基线（引用 Δ 时的分母）

| 层 | 值 | 出处 |
|---|---:|---|
| 上游整数帧标签 | 50.69 | `b3fa8ce` 全量 test（归档 D5 §2） |
| 连续标签口径 | 83.41 | `978002e`（+32.72；本地切片仅 +4.61，量级差异未解，归档 D5 §3） |
| S1 软目标 | 84.43 | `4ebb57e`（+1.02） |

## 4 关键前提（缺一不可）

1. **`AUVIRE_QUALITY=0`**：仓库默认 config 带 MAQS 质量头（+1.12M 参数，+9.3%），
   会吃掉 **0.21pp**（85.13 vs 85.34）且超参数预算。
2. **`AUVIRE_LR` 必须显式设置**：默认 1e-3 会摧毁权重（val 84.34 → 81.65）。
3. **2 epoch 即饱和**：3ep 与 2ep 权重逐位相同（最佳 ckpt 未刷新）；第二段续训 85.06（不累积）。
4. **scheduler 空转**：`ReduceLROnPlateau(patience=7)` 在 2ep 内不 step ⇒ 常数 lr 精调。

## 5 复现命令

```bash
BASE=$(ls ckpt/s1_softcls/*.pth | head -1)
AUVIRE_INIT_CKPT="$BASE" AUVIRE_QUALITY=0 AUVIRE_LR=2.5e-4 AUVIRE_EPOCHS=2 AUVIRE_WORKERS=6 \
AUVIRE_FOLDER=ckpt/ft2_noq_lr25 AUVIRE_LABEL_MODE=continuous AUVIRE_KEEP_CKPT=1 \
ARM=ft2_noq_lr25 bash scripts/run_arm.sh
```

- 代码：`scripts/train.py`（`AUVIRE_INIT_CKPT` / `AUVIRE_LR` 两个分支）、
  `src/training.py`（`_load_initial_weights`，在 optimizer 创建前调用）。
- 默认关闭：不设这两个变量时行为与基线逐位一致。
- 期望：`tap@0.95 85.58`。**本地不能复现该数值**：本地 `utils/lavdf_*.json` 是
  5,000/1,000/1,000 切片，服务器为 78,703/31,501/26,100 全量。

## 6 辅助证据

| 项 | 数值 |
|---|---|
| dev 3k（不受 test 选模偏差影响） | 83.71 → **84.79（+1.08）** |
| 段长分桶（test 3k，vs S1） | <1s 90.60% vs 89.71%；1–3s 89.23% vs 88.55%（两桶同向） |
| val（dev 前 3000） | dev 3k 上 AP@0.5 98.00（S1 98.25，−0.25 < 0.3） |

## 7 已知局限（写论文必须同时报告）

1. **L2 瑕疵**：lr 是在 4 个全量 test 结果中选的（1e-4/1.5e-4/2e-4/2.5e-4），
   严格口径应改报 dev 的 **+1.08**；test 的 +1.15 含选择偏差（上界约 0.26pp）。
2. **单 seed 不构成复现**：流水线对 seed 确定（`ft2_noq_lr2` 与 `_s2` 逐位相同），
   故用 lr 邻域三点替代 3-seed。
3. **2×2 正交性缺两臂**：全仓库无 S1-off 的 32ep 权重（已被 `delete_ckpt` 删除），
   协议与 S1 的可加性目前只用结构性论证（改动面/失效机制不同）。
4. **机制解释**：32ep 内 `patience=7` 未走完衰减 ⇒ 高 IoU 工作点未收敛；这是**训练协议**，
   不是结构创新，也不能与"更好的模型"混为一谈。

## 8 归档指针

| 内容 | 位置 |
|---|---|
| D1–D8 全文、D5 原始数字台账、diag_buckets/diag_boundary | `vault/90-归档/auvire-docs-20261128.zip` |
| 9 个已删探针脚本 + 2026-11-25 交接记忆 | `vault/90-归档/scripts-trimmed-20261128.zip` |
| 仓库全历史 bundle（127MB，25 refs） | `vault/90-归档/auvire-20261128-full.bundle` |
| 否定空间（9 族被否证的细节） | vault `20-实验记录/`、`10-创新点/` 各卡 + 上述 zip |

## 7 创新点4（N5）否证摘要（2026-12-06 并入，原 docs/n5 编号文档已删）

- 判定：九臂全部未过 §14.1 路径B；最佳 `n5_glr_c2` = 85.2139，Δ −0.367 vs 同树对照 `n5_ctrl` 85.5810；
  同树 scratch 对照 84.4292 逐位等于历史 S1 84.429（证明未混入其它变量）。
- 三条可复用结论：① 剩余 +7.7pp 中 +5.54pp 全在 342 条双伪造段视频；② 双段第 2 段框 IoU≥0.95 仅 47.4%（第 1 段 97.1%）⇒ 瓶颈是框精度；③ NMS 入选损失 20.1pp（67.5%→47.4%），oracle 选择上界 +2.40pp。
- 摘要与开关：`docs/n5/README.md`；全文：vault `创新点4-完整档案`；证据：`/3240608030/auvire-n5`。

## 9 2026-12-06 新轮次只读诊断（R1，无训练，口径 3k test / 臂 ft2_lr25）

| 项 | 值 | 出处 |
|---|---:|---|
| 复算 AP@0.5/0.75/0.95 | 98.825 / 96.393 / 85.767 | `results/diag/dup_ft2lr25_3k.json`（与原 n5b json 逐位相同） |
| 高分（≥0.99）提案 precision@IoU0.95 | 95.80%（2169 → 2078） | 同上 |
| NMS 后好框覆盖 | 90.24%（9.76% 的 GT 无 IoU>0.95 提案） | 同上 |
| NMS 前好框覆盖 | 97.78% | `results/diag/n5b_ft2lr25_3k.json` |
| oracle FP 过滤上限 | +1.49pp（AP@0.95 87.25） | dedup json |
| 只留 TP 上限 | +4.43pp（90.20） | 同上 |
| IoU≥0.7 聚类去重 | −1.98pp（83.78） | 同上 |

结论：**"重复高分误报"假设被预注册条件证伪**（95.8% ≥ 90%），集合匹配/一对一分派族不进实现；
剩余 ≥1pp 缺口定位到 **NMS 吞掉 7.54pp 好框**（提案生成/解码侧）。

## 10 2026-12-06 R2：三组 V3 判别（只读，3k / ft2_lr25，基线与官方逐位同）

| 实验 | 结果 | 脚本/JSON |
|:--|:--|:--|
| D1 高分误报 | score≥0.99 提案 precision@0.95 = 95.80% ⇒ 误报假设证伪 | `scripts/diag_dup.py` / `dup_ft2lr25_3k.json` |
| D2 解码变体 | NMS IoU0.6/0.7 +0.10/+0.20、sigma0.3 −0.61、不抑制 +0.18、WBF −2.6/−3.0、峰值提案 0 分、单尺度 84.0-85.2 | `scripts/diag_proto.py` / `proto_ft2lr25_3k.json` |
| D3 簇内序 oracle | 只重排簇内分数：AP@0.95 85.77→**90.39（+4.62）**，AP@0.75 +1.03、AP@0.5 +0.18；阈值 0.7 分簇 +4.13；全域 oracle 93.50 | `scripts/diag_rank_probe.py` / `rankprobe_ft2lr25_3k.json` |

结论：AP@0.95 的缺口是**近重复簇内谁压制谁**（soft-NMS 语义），解码侧无解（D2 全灭），训练侧簇内序监督（C-ORD，0 参数）是唯一过 V3 的候选。

## 11 2026-12-06 R3：C-ORD 实现与启动（服务器唯一写面）

- 可学性判别 `scripts/diag_ord_probe.py`→`results/diag/ordprobe_ft2lr25_3k.json`：簇内（IoU≥0.5，score≥0.3）Kendall τ 均值 **0.0398**、中位 0.0423、违反率 **46.9%**（356 万对），τ≥0.9 的簇仅 1.27% ⇒ **序与 IoU 几乎无关，可学**。
- 补丁（`cp -n` 备份在 `.bak_20261206_cord/`）：
  - `src/losses.py`：`CombinedLoss.__init__` 增 4 个参数（`ordinal_weight/margin/iou_min/gap`，默认 0/0.05/0.5/0.02）；新增 `ordinal()`（重叠对 ≤0.5 IoU、|ΔIoU|≥0.02、只取正帧、上三角）+ `ordinal_loss()` 逐尺度；`forward` 末 `if self.l_ord: loss += l_ord * ordinal_loss`。
  - `src/training.py` `get_criterion` 透传 `ordinal_weight/ordinal_margin`。
  - `scripts/train.py` 增开关 `AUVIRE_ORD`（权重）、`AUVIRE_ORD_MARGIN`，**默认关**。
- L7 等价（CPU 单测 `/tmp/l7_cord.py`）：旧模块 vs 新模块同输入同 seed，`old=0.558674335480 new=0.558674335480 equal=True`（**逐位相同**）；开 `ordinal_weight=0.1` 时 loss 有限、score 通道有新梯度。
- 冒烟：`AUVIRE_TRAIN_LIMIT=64 AUVIRE_EPOCHS=1 AUVIRE_ORD=0.1` 跑通（epoch 0:00:01）；末尾 64 条切片下 test 报 `complete batch is invalid`（切片口径问题，与机制无关）。
- 正式臂（后台）：`ARM=cord_s1_2ep AUVIRE_FOLDER=ckpt/cord_s1_2ep AUVIRE_INIT_CKPT=ckpt/s1_softcls/*.pth AUVIRE_LR=2.5e-4 AUVIRE_ORD=0.1 AUVIRE_QUALITY=0 AUVIRE_EPOCHS=2 AUVIRE_LABEL_MODE=continuous`；epoch 0 用时 10:46。对照 = `ft2_noq_lr25`（同协议、ORD 关）85.58。
