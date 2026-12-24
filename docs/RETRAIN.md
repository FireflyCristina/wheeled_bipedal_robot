# 从训练到固件权重

在仓库根目录执行。训练入口 [training/run.py](../training/run.py) 将航向保持和 107 两套同名 Python 模块放在不同进程中运行。只需要当前仓库、依赖包和本机工具链。训练生成的文件放在 `experiments/`，不覆盖已选中的模型或固件。

## 环境

验证环境为 Windows、Python 3.12、PyTorch 2.6.0+cu126、NumPy 2.5.5、MuJoCo 3.17.0 和 Gymnasium 1.3.0。先安装与本机驱动匹配的 PyTorch，再安装 [requirements.txt](../requirements.txt)。使用 CPU 运行航向策略时需要 MinGW-w64 的 g++ 在 PATH 中。PlatformIO 只在编译固件时使用。

```powershell
python -m pip install -r requirements.txt
python -c "import torch, mujoco, gymnasium, numpy; print(torch.__version__, torch.cuda.is_available())"
python -B training/run.py verify
```

主线训练需要第二条命令显示 True。最后一条命令用随包学生在临时目录重新生成头文件，分别与两个历史工程的 s3_weights.h 和主线的 weights_107.h 比较。它核对模型与固件之间的对应关系，不会启动训练。

## 048 与 055-final

两个工程部署的学生网络完全相同。055-final 的遥控补偿和行驶控制保留在它自己的 C++ 工程里。训练从上一阶段的 [parent.pt](../training/heading/parent.pt) 热启动，不需要更早的实验目录。随包的 [teacher.pt](../training/heading/teacher.pt) 和 [student.pt](../training/heading/student.pt) 分别是原第 12 次 PPO 更新和第 80 轮蒸馏的结果。

```powershell
python -B training/run.py heading --out experiments/heading
```

入口用 048 的 [主机接口](../versions/048/test/host/adaptive.cpp) 编译本次训练的动态库。随后在 MuJoCo 中运行 12 次 PPO 更新，每次 12 个环境各走 1,400 步，使用 6 个工作进程。教师接受航向保持与横向误差反馈。蒸馏时采集 30 条轨迹，前 26 条用于拟合，余下 4 条用于选模。学生使用两帧共 36 个输入、两层各 32 个隐藏单元和 4 个动作输出。

| 输出文件，路径相对本次输出目录 | 含义 |
|---|---|
| teacher/policy.pt、teacher/heldout.json | 本次入选教师及独立场景评测 |
| student/policy.pt、student/paired.json | 本次入选学生及师生对照 |
| student/four-axis.json | 速度、转向、高度、侧倾的 12 条验证轨迹 |
| s3_weights.h | 两个工程通用的新权重 |

单独导出原学生可执行 `python -B training/heading/export_s3.py training/heading/student.pt s3_weights.h`。若要对照新模型，请在工程副本中替换对应的 `versions/048/src/s3_weights.h` 或 `versions/055-final/src/s3_weights.h`，保留各自的控制代码。

## 106 → 107 → 107R2 RC600

以下三条命令各自独立，选择需要的起点即可。每次指定尚不存在的目录。

```powershell
python -B training/run.py 106 --out experiments/full
python -B training/run.py 107 --out experiments/tune
python -B training/run.py distill --out experiments/distill
```

从 106 开始时，程序从随机策略训练 106，再把新入选的 106/best.pt 送入 107。从 107 开始时使用随包的 106 第 55 步。从 distill 开始时使用随包的 107 第 20 步。随包模型按固定 SHA-256 核对。新训练时按实际检查点记录父模型摘要和入选步数，重新训练的最优步数可能变化。

蒸馏输出在本次运行的 D8 目录。检查 fit.json 中的验证误差、validation107.json 中的 756 条场景评分以及 validation.json 中的 MuJoCo 评测，再决定是否在工程副本中用 D8/weights_107.h 替换 src/weights_107.h。107R2 使用已有的在线修正、抑振和遥控逻辑，无需单独训练 R2 网络。

### 分阶段运行与断点恢复

下面演示如何显式传入自己训练的各阶段模型。若 106 或 107 中断，先确认进程已退出、移走该轮目录中的 STOP 标记，再对中断的那一条命令追加 `--resume`，其余参数保持不变。蒸馏重新运行时选择新的输出目录。

```powershell
$env:PYTHONPATH="sim;tools"
python -B sim/train_106.py --root experiments/manual/106
python -B sim/train_107.py --parent experiments/manual/106/best.pt --root experiments/manual/107
python -B sim/distill_107.py --teacher experiments/manual/107/best.pt --out experiments/manual/D8
python -B sim/deploy_107.py --teacher experiments/manual/107/best.pt --out experiments/manual/D8
```

固定场景、选模标准及原始模型表现详见[训练结果](TRAINING_RESULTS.md)。重新导出的模型需要重新评测，原实机记录只对应随包权重。
