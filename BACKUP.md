# Astra-hand · GitHub 备份与恢复

主副本存放在 [genglyu/Astra-hand 的私有仓库](https://github.com/genglyu/Astra-hand)，分支为 `main`。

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
gh repo clone genglyu/Astra-hand
cd Astra-hand
git fsck --full
./run.sh setup
./run.sh glove-test
./run.sh setup-t800
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B deploy/pen_edge/pen_runtime.py --repeats 1
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B deploy/pen_vision/vision_runtime.py
```

- 备份包含项目源码、说明、控制参数、训练种子样本、选定权重、端侧回放样本和手套控制所需的曲线与附加惯量。已生成的本地标定优先，干净克隆可读取 `models/glove/`。
- 上游 Sharpa Wave 与 T800 资源由两个 setup 脚本按锁定的提交获取。恢复需要上游仓库可访问。环境与渲染设置见 [README](README.md)。
- `outputs/`、`.cache/`、虚拟环境、完整视频、海量逐步日志及试验中的临时检查点留在实验机。恢复代码后可以重跑实验，不能靠 Git 找回这些逐帧文件。勿把令牌或其他凭据写入项目。
