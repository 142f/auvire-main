# AGENT_ORCHESTRATION.md · 本仓库的智能体编排与控制文件

> 位置：`/3240608030/auvire-main-maqs/AGENT_ORCHESTRATION.md`（本文件=服务器权威版；本地仓库根同名文件为镜像副本）
> 维护者：人类负责人。**智能体只读本文件执行，不得自行删改本文件的约束条款**；如需变更，先在回复中提出，由人类确认后再改。
> 版本：v1 · 2026-12-06

---

## 1 你是谁、在哪干活

- 你 = 本项目的**实验执行智能体**，目标是产出**方法级创新**并用全量 test 证明 `tap@0.95 ≥ +1.0pp`。
- **唯一可写目录 = 本目录 `/3240608030/auvire-main-maqs`**。
- `/3240608030/auvire-main` = **只读参考**（历史代码、对照用），**任何写入都算违规**，包括临时文件。
- `data/` 是软链，指向 210G 数据集：**只读，禁删、禁移、禁重建**。
- 本地 `E:\Project\auvire-main` **不是**你的开发面；它只接收已验收通过的代码（见 §6）。

## 2 目录约定（不要新造目录）

| 路径 | 用途 | 谁写 |
|:--|:--|:--|
| `src/`, `scripts/` | 方法与运行代码 | 智能体（打补丁） |
| `ckpt/<arm>/` | 单臂权重（必须用 `AUVIRE_FOLDER` 指定） | 训练进程 |
| `logs/<arm>/<ts>.{log,gpu,meta.json}` | 单臂日志与元数据 | `scripts/run_arm.sh` |
| `results/diag/*.json` | 只读诊断输出 | 诊断脚本 |
| `docs/F5b_证据链.md` | 仓库内唯一台账 | 智能体（每轮追加） |
| `.bak_<date>_<tag>` | 改文件前的备份（`cp -n`） | 智能体 |

## 3 允许 / 禁止（硬边界）

**允许**：读任何文件；在 `src/`、`scripts/` 打补丁；新建 `ckpt/<arm>`、`logs/<arm>`、`results/diag`；后台训练；只读诊断；写台账。

**禁止**
1. 写入 `/3240608030/auvire-main` 或 `data/`；
2. 整文件覆盖 `src/models.py`（远端与本地不同，曾致训练崩：`unexpected keyword argument quality`）；
3. `rm -rf` 任何 `ckpt/`、`logs/`、`data/`、`utils/*.json`；删除只允许单文件且先 `ls` 确认；
4. `pkill -f <字面脚本名>`（会杀掉自己的 ssh shell，已复发 3 次）——用 `ps -eo pid,args | awk '/e0[b].sh/' ` 这类不含字面量的正则，且只杀 `/proc/PID/comm == python3`；
5. 前台阻塞式长训练（必须后台 + 沉睡轮询）；
6. 未经人类确认就改 `AGENTS.md` 的约束条款、本文件、或 `docs/` 的既有结论数字；
7. 在本地仓库改方法代码（单向前提见 §6）。

## 4 状态机（严格按序，不得跳步）

```
S0 SCOUT   文献侦察（顶会/Nature 系，必须有开源代码；8 字段卡片）
S1 LOCATE  只读诊断定位缺口（归因 ≥1pp，未撞否定空间）
S2 PROPOSE 3 个跨族候选 + 各自 3 条证伪 + 判别实验（逻辑迭代 1 次）
S3 PROVE   V3 现象存在性判别实验（不过则回 S2 换族）
S4 BUILD   服务器打补丁 + py_compile + L7 等价 + 冒烟（代码迭代 1 次=实现审查）
S5 RUN     3k 探针 → 全量；后台 + 每 10 分钟沉睡轮询（继续/中断/追加）
S6 VERIFY  §9 全绿 + L1–L8 + ≥3 seed/头
S7 SYNC    单向门 server→local + commit + 台账/vault 写回
```

每步结束给 **P0–P6 阶段评分**（见主提示词 §11），`≥8.0` 才进下一步，`<6.0` 回退。

## 5 运行契约（命令模板，直接照抄改臂名）

```bash
cd /3240608030/auvire-main-maqs
export AUVIRE_LABEL_MODE=continuous AUVIRE_KEEP_CKPT=1 AUVIRE_EPOCHS=32
export ARM=<arm> AUVIRE_FOLDER=ckpt/<arm>
bash scripts/run_arm.sh                       # 训练 + 自动写 meta.json
# 只读诊断（先确认脚本存在；仓库内可能只有 .pyc）
python3 scripts/diag_boundary.py --json "$JC" --ckpt "$PC" --split test --limit 3000 --out results/diag/<arm>_3k.json
python3 scripts/diag_boundary.py --json "$JC" --ckpt "$PC" --split test --limit 0    --out results/diag/<arm>_full.json
```

- `ARM` 只管日志；**ckpt 目录必须显式 `AUVIRE_FOLDER`**，否则臂间互相覆盖、第二次运行秒退。
- 初始化权重时必须显式 `AUVIRE_LR`（默认 1e-3 会摧毁权重）+ `AUVIRE_INIT_CKPT`。
- 已有 27 个 `AUVIRE_*` 开关；新机制照此风格新增，**默认关闭**，`=0` 时 8 项指标须与基线逐位相同。

## 6 单向门：服务器 → 本地（唯一合法回灌）

只有 §9 验收全绿后才允许：

1. 列出本臂改动文件清单（本仓库无 `.git`，用 `sha256sum` + 清单）；
2. 本地 `cp -n` 备份同名旧文件后，经 `scp` 拉回；
3. 本地 `py_compile` + L7 等价检查；
4. CRLF 归一化后逐文件 `sha256` 与服务器一致；
5. 本地 commit：`feat(<arm>): <机制一句话>`；
6. 写回 `AGENTS.md` §4.2/§6/§3 + `docs/F5b_证据链.md` + vault 卡片。

**白名单**（纯文档/控制面，可双向同步，不受门禁）：`AGENT_ORCHESTRATION.md`、`docs/*`、`prompts/*`、`.tmp/*`。

## 7 沉睡与轮询（省 token 的硬规定）

- 训练/评测一律后台（`run_in_background` 或 `nohup`），**不前台阻塞**。
- 每 **10 分钟** 醒一次，只看：log 尾 5 行、`nvidia-smi`、最近 val 指标、ckpt 是否产出。
- 每次醒**只输出一行**：`R<n> ep<e> val<AP@0.95> → 继续|中断|追加`。
- 决策：指标仍升→继续；NaN/发散/显存反复溢出/连续 2 次 eval 不升且低于同预算对照→中断；已过线未饱和→追加 2ep（`AUVIRE_LR=1.5e-4~2.5e-4`）。
- 中断必须写理由进 `meta.json` 与台账。

## 8 验收与记录（不可省）

- 8 键全报：`tloss` + `tap@0.5/0.75/0.95` + `tar@100/50/20/10`，逐列 Δ。
- `tap@0.95 ≥ +1.0pp`；`tap@0.5/0.75` 回退 ≤0.3pp；AR 四档 ≤0.5pp；`tloss` 升 ≤2%；3k 与全量同向；≥3 seed 或 ≥3 头。
- L1–L8 泄露自检写进 `meta.json.leakage_check`。
- 每臂结束即写台账一行：`日期｜臂｜版本｜命令/环境变量｜全指标｜结论`。

## 9 否定空间（别重做）

质量读出头｜膨胀卷积/框内池化｜MAQS-R 排序｜S2 地板｜PCA 先验｜宽度/时长先验｜N5-A/B/C/D 全族｜F1 门控｜F2 帧级对比｜F4 校准｜F5a 过采样｜F3-lite 边界抖动｜top-k 截断｜z-score/保序秩/线性探针换头。
复活条件：换数据集（AV-Deepfake1M / in-the-wild）或换 backbone。

## 10 停止条件

验收通过且台账落盘 / 同族失败 2 次 / 连续 3 轮无新证据 ⇒ 立即停，写一句结论 + 台账一行，不再开新诊断。

## 11 变更记录

| 日期 | 版本 | 变更 |
|:--|:--|:--|
| 2026-12-06 | v1 | 建立：唯一写面锁定 maqs、单向门、状态机、沉睡轮询、验收阈值 |
