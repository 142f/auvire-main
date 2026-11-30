# docs/n5 — 创新点4（N5 跨视频排序与实例发现）过程文档

> **状态：已否证（2026-11-29）。** 九臂全部未过线，最佳 `n5_glr_c2` = 85.2139（test 26,100，Δ −0.367pp vs 同树对照 `n5_ctrl` 85.5810）。
> 本目录**不是**「可用方法」，而是九臂实验换来的三条可复用结论的原始台账；成品结论见 vault `10-创新点/创新点4-N5-跨视频排序与实例发现/创新点4-完整档案.md`。

## 1 目录内容

| 文件 | 作用 |
|---|---|
| `D1_文献准入表.md` | 论文/仓库准入规则（能否挂进现有 forward/loss） |
| `D3_问题清单与候选方案.md` | 现象→量化证据→根因→可证伪判据→上界→成本；含排除性结论 |
| `D4_逻辑三版L0L1L2.md` | L0 假设 / L1 自我反驳 / L2 修订逻辑 |
| `D5_代码两版C0C1.md` | C0（softplus，正样本 rel>0.5）、C1（violation-only hinge，rel>0.5）两版实现说明 |
| `D6_轮询台账.md` | 训练等待期每 10 分钟轮询记录（时间线证据） |
| `D7_三轮迭代记录.md` | 三轮 Review/定位/修正/推进 + 反思五问，逐轮全 8 键 |
| `D11_实验登记表.md` | 九臂全量 test 8 键 + 3k 机制诊断汇总 |

## 2 重要：现行代码 = C2，不是 C0/C1

`src/losses.py: global_rank_loss()` 是 **C2 形式**（violation-only hinge + 正样本 `rel >= 0.95` 硬编码，见函数内注释）。
C0（softplus）与 C1（`rel > 0.5`）**无法用环境变量切回**，差异见 `D5_代码两版C0C1.md`；如需重跑这两版，按该文件说明改 2 行即可复现。

## 3 复现入口

| 组件 | 开关（默认全 0，即逐位回基线） | 代码 |
|---|---|---|
| A 跨视频 listwise 排序 | `AUVIRE_GLR` / `AUVIRE_GLR_MARGIN` / `AUVIRE_GLR_K` | `src/losses.py: global_rank_loss` |
| B 逐段 max 监督（MIL） | `AUVIRE_MIL` / `AUVIRE_MIL_IOU` | `src/losses.py: instance_max_loss` |
| C 实例丢弃/替换 | `AUVIRE_IDROP` / `AUVIRE_IREPL` | `src/training.py: drop_one_instance / replace_one_instance` |
| D 两段式推理（原型，未入库） | 命令行 | 服务器 `/3240608030/auvire-n5/diag_n11*.py` |

证据位置：服务器 `/3240608030/auvire-n5`（`ckpt/<arm>`、`logs/<arm>/*.meta.json`、`results/diag/*.json`）。

## 4 已移出本目录（vault 已有等价全文，2026-11-30）

`D2_代码考古与五面代价表.md`、`D8_验证矩阵.md`、`D9_阶段评分与复审.md`、`D10_创新点卡_N5诊断结论.md`、`D10_创新点卡_N5C_IDT.md`、`D10_实验卡_草稿.md`
→ 内容分别落在 vault `创新点4-完整档案` §2/§6/§13 与 `20-实验记录/2026-11-28_N5九臂总实验卡` §6。
