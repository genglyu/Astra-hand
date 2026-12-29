# Astra-hand · GitHub 备份与恢复

远端备份目标是 [genglyu/Astra-hand 的私有仓库](https://github.com/genglyu/Astra-hand)，分支为 `main`。

开发过程中按实验节点备份。完成一项可重跑的改动、确定新权重或修复测试后，检查本次新增文件和差异，运行相关测试，分批提交并推送。长实验开始前先保存能重现该轮的代码、参数与权重。每次推送后从远端重新读取分支，核对两端提交号。仓库中没有定时任务，空闲期间不会自动扫描或上传本机文件。

```bash
git status --short
git diff --cached --stat
git diff --cached --check
# 提交已检查的改动后
git push origin main
test "$(git rev-parse HEAD)" = "$(git ls-remote --exit-code origin refs/heads/main | cut -f1)"
```

## 恢复

```bash
git clone --single-branch -b main https://github.com/genglyu/Astra-hand.git
cd Astra-hand
git fsck --full
python3 research/parallel.py --list
./run.sh setup
./run.sh glove-test
./run.sh setup-t800
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B deploy/pen_edge/pen_runtime.py --repeats 1
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B deploy/pen_vision/vision_runtime.py
```

- 备份包含项目源码、说明、控制参数、训练种子样本、选定权重、端侧回放样本和手套控制所需的曲线与附加惯量。已生成的本地标定优先，干净克隆可读取 `models/glove/`。
- 上游 Sharpa Wave 与 T800 资源由两个 setup 脚本按锁定的提交获取。恢复需要上游仓库可访问。环境与渲染设置见 [README](README.md)。
- `outputs/` 中的原始数据、`.cache/`、虚拟环境、完整视频、海量逐步日志及试验中的临时检查点留在实验机。恢复代码后可以重跑实验，不能靠 Git 找回这些逐帧文件。勿把令牌或其他凭据写入项目。

## 离线副本

`main` 包含全部专题的提交历史。远端不可用时，先备份这个引用。Git 包只含已提交内容，实验原始数据和工作区改动需要另存。恢复访问后，按顶部命令推送并核对远端提交。

```bash
mkdir -p outputs/backups
file="$PWD/outputs/backups/astra-main-$(date -u +%Y%m%dT%H%M%SZ).bundle"
git bundle create "$file" refs/heads/main
git bundle verify "$file"
git bundle list-heads "$file"
```

在新目录恢复。把 `file` 指向备份文件，保留 `bundle` 远端以便核对原副本。

```bash
git clone --single-branch -b main -o bundle "$file" Astra-hand-restored
cd Astra-hand-restored
git fsck --full
python3 research/parallel.py --list
git remote add origin https://github.com/genglyu/Astra-hand.git
```

从不同时间点还原时，先用 `git fetch origin` 比较远端新提交。环境与上游资产按[项目说明](README.md)准备。恢复[暂停批次](research/PAUSED.md)另需相应的轨迹归档。

## 2026-12-29 项目整理记录

整理前的 `main` 为 `bf47eeb`，已包含弹性机构 `f208701`、转笔 `9cda568`、视觉 `f48bde8`、近景操作 `302dfb8` 的全部历史。可以通过提交号查看当时的代码。整理前的五个引用另保存在 Moying5090 的 `outputs/backups/astra-20261228T164151Z.bundle`。

整理时各目录中 Git 忽略的文件先归档到实验机 `outputs/backups/unify-bf47eeb/<专题>/`，同级的 `<专题>.jsonl` 记录原路径、迁移分类和校验值或链接目标。按以下规则合并到主项目。

- 主目录缺少的 7,141 个输出条目已补齐，其中 9 个环境或模型链接改为相对路径。
- 20,350 个相同条目沿用主目录已有文件。261 个同名异版文件保留两份，主目录原件不变。归档中的 `conflicts.jsonl` 逐行记录专题、相对路径、归档版本和主目录版本的 SHA-256。
- 旧缓存仅随本地目录归档。旧快照中的绝对链接保留原文，日常运行使用主项目的环境和数据。该目录含本机缓存，不随 Git 上传。

### 清理中间数据后的保留范围

对照迁移清单，逐份核对主目录、归档和清单的 SHA-256 后，移除了 27,482 份相同的归档副本。原始数据从主项目相对路径读取，261 份同名异版仍可在归档中找到。另清理了 29,784 张可由已有姿态记录重新渲染的 PNG 缓存。逐文件清单位于上述归档目录中的 `removed-duplicates.jsonl` 和 `removed-render-frames.jsonl`。

迁移目录现只保留部分文件，不能单独恢复整个实验。备份原始数据时同时保留主项目的输出、同名异版和[断点归档](research/PAUSED.md)。重新合成早期演示可能需要先渲染中间帧。
