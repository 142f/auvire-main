# 第三项：Linux/Docker 环境下的推理复现与一致性验证

## 0 结论先说
- **训练/推理一直跑在 Linux 上**（服务器 `10.252.18.70:30356`，进程是 Linux 用户态进程）；本仓库所有结果（84.43 / 85.58 / N5 九臂）都是 Linux 下产出。
- **Xshell 不是 Linux 平台**，它只是 Windows 上的 SSH 终端客户端：本地敲命令 → SSH → 服务器上的 **Linux shell（bash）** 执行。所以"用 Xshell"= "在 Windows 上开一个窗口操作 Linux"。
- 因此"在 Linux/Docker 环境下完成推理复现与一致性验证"要做的不是换系统，而是：**在 Linux 侧把同一份权重、同一解码路径跑两遍，证明结果逐位一致**；Docker 只是把这条 Linux 路径**封装成可移植镜像**（可选）。

## 1 三个环境层级（别混）
| 层级 | 位置 | 作用 | 本项目管理方式 |
|---|---|---|---|
| 编辑/编排 | Windows（`E:\Project\auvire-main`） | 改代码、写文档、跑 git | 本地 git 仓库（`main` @ 135b1c5） |
| **执行** | **Linux 服务器**（`/3240608030/auvire-n5`） | 训练、推理、诊断、出指标 | 逐文件 md5 同步 + `AUVIRE_FOLDER` 隔离臂 |
| 封装（可选） | Docker 镜像 | 把"Python 3.10 + torch + CUDA + 代码"冻结 | 目前**未做**（见 §3） |

## 2 一致性验证要证什么（4 条）
| # | 断言 | 判据 |
|--:|---|---|
| C1 | 环境可复述 | `uname -a`、OS 版本、`torch.__version__`/`torch.version.cuda`、驱动版本、`nvidia-smi` 全部落盘 |
| C2 | **同一权重、同一命令跑两遍，8 键逐位一致** | 两次 `test.py` 的 `tloss/tap*/tar*` 差 < 1e-9（浮点按 repr 比较） |
| C3 | 代码不可漂移 | 推理前对 `src/*.py`+`scripts/*.py` 做 md5 清单，两次运行前后一致 |
| C4 | 诊断脚本可重算 | 用已缓存 `n5b_*.npz` 重跑 `diag_n5e.py`，输出与存档 JSON 的数值差 < 1e-6 |

## 3 现状与缺口（2026-12-04 实测）
- 服务器 SSH **端口 30356 拒绝连接**（`Connection refused`），本机 `docker` 命令不存在、WSL 未安装发行版 ⇒ **本轮无法执行 C1–C4**。
- 服务器上是否装了 Docker **未确认**（脚本已包含检测项，恢复连通后一条命令即可判定）。

## 4 怎么用
服务器恢复后，在**服务器**上执行：

    cd /3240608030/auvire-n5
    bash verify_linux_consistency.sh          # 产物落在 results/verify/

脚本产出：
- `results/verify/env.txt`（C1）
- `results/verify/run1.txt` / `run2.txt` / `diff.txt`（C2）
- `results/verify/code_md5_before.txt` / `_after.txt`（C3）
- `results/verify/diag_recompute.json` + 与存档的 diff（C4）
- `results/verify/VERDICT.md`（自动汇总 PASS/FAIL）

## 5 Docker（可选，若要走"镜像级复现"）
前提：服务器有 docker 且能拉 nvidia/cuda 基础镜像（镜像 ~8GB，需先确认磁盘）。
思路：`nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` + `pip install -r requirements.txt` + 挂载 `data/`（210G **不要打进镜像**）+ 只读挂载 ckpt，然后跑同一脚本。
Docker 的价值是**冻结 Python/驱动之外的环境**；它不能替代 §2 的 C2（同机两跑）——两者互补。
