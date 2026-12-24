# 双腿轮足平衡机器人 · ESP32-S3 神经网络控制

一块 ESP32-S3 同时控制两个无刷轮和四个腿部舵机。机器人需要在前进、倒车、转向和改变腿高的同时保持平衡，松杆后还要尽量停在原地。我们在仿真中训练控制策略，再把它压缩成每 5 ms 运行一次的小网络。

[项目背景与控制思路](docs/PROJECT.md) · [硬件与标定](docs/HARDWARE.md) · [训练环境与效果](docs/TRAINING_RESULTS.md)

![104 第 70 步组合指令仿真，青色为响应，橙色为目标](docs/media/104-step070-mixed.jpg)

[观看 10 秒组合指令视频](docs/media/104-step070-mixed.mp4) · 104 第 70 步的历史仿真，包含前进转弯、停车、倒车和两次外力扰动。[逐段解读](docs/TRAINING_RESULTS.md)

## 实机运行

**当前最佳实机版本为 [107R2 RC600](docs/107R2_BEST.md)**，使用 107 Step 20 的 D8 蒸馏策略、在线校准和 C 方案周期预测抑振。见 [版本清单与 SHA-256](release/CURRENT_BEST.json)。默认构建仍指向旧程序，请显式指定环境。

开机前将 CH5 拨到上档，托平机身，保持前后髋轴等高、左右放平。等自检和至少 2 秒、500 帧静置采样完成，串口出现 READY 后下拨 CH5 启动。回拨到中档或上档立即停机并释放腿。重新启动要先回上档。

当前针脚定义在 [src/v8_config.h](src/v8_config.h)，孔位及电源网络见 [V9 实装图](docs/perfboard-layout-v9-human-reviewed.json)。

| 功能 | ESP32-S3 GPIO | 设备 |
|---|---|---|
| I²C A · SDA / SCL | 10 / 11 | 右轮 M2 编码器 `0x36`、#1 MPU6050 `0x68`、#3 MPU6050 `0x69` |
| I²C B · SDA / SCL | 16 / 17 | 左轮 M1 编码器 `0x36`、#2 MPU6050 `0x68`、PCA9685 `0x40` |
| M1 · IN1 / IN2 / IN3 / EN / NFLT | 6 / 5 / 4 / 7 / 15 | DengFOC Mini M1 |
| M2 · IN1 / IN2 / IN3 / EN / NFLT | 13 / 12 / 9 / 18 / 8 | DengFOC Mini M2 |
| PCA9685 · OE | 21 | 低电平使能 |
| 接收机 · 信号 | 35 | SBUS 接收 |

#1 和 #2 的 AD0 接 GND，#3 的 AD0 接 3.3 V。PCA9685 的 `VCC` 接 3.3 V 逻辑电源，舵机由独立电源接入 `V+`，各路共地。首次连接 ESP32 前，实测两路 NFLT 和 M.BUS 的信号电平符合 3.3 V GPIO 要求。

## 构建与版本选择

在项目根目录用 PlatformIO Core 构建。三个工程均使用 ESP32-S3 和 Arduino，依赖版本见各自的 platformio.ini。

| 版本 | 构建命令 | 实机记录 |
|---|---|---|
| 107R2 RC600 | `pio run -e trace-107r2` | 当前首选。串口 921600，标识 `107R2/20 RC600`，默认 mode=3 |
| [055-final](versions/055-final) | `pio run -d versions/055-final` | 055 最终复测版，CH4 软件补偿 +176，保留腿差与转向补偿 |
| [048](versions/048) | `pio run -d versions/048` | heading-1218 回退版，满杆目标 0.35 m/s。实机反馈优秀，仍有左右转速差 |

Windows 下若 SimpleFOC 安装时提示示例文件路径过长，可把项目解压到较短路径，或在根目录执行 PowerShell 命令 `$env:PLATFORMIO_LIBDEPS_DIR="$PWD/.pio/libdeps"`，再运行上表的构建命令。

048 和 055-final 各自包含对应的源码、权重头文件、库与构建脚本。两者按实机反馈保留，未在统一条件下做排名。主线的遥控端点、传感器零偏和安装方向对应原机，移植前需按自己的硬件核对。

## 训练和验证

[106 从头训练](sim/106_TRAINING.md) 的第 55 步是 [107 续训](sim/107_TRAINING.md) 的起点。第 20 步教师经蒸馏得到 [D8 学生](release/107-step020/student.pt)。两个教师检查点、配置和逐轮指标在 [sim/runs](sim/runs)。仅使用固件时无需 Python。

在 Python 3.12 环境安装依赖。106/107 主线训练和蒸馏需要支持 CUDA 的 PyTorch，048 和 055-final 共用的航向保持策略使用 CPU 和 MinGW-w64 的 g++。以下命令使用 PowerShell。

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH="sim;tools"
python -B -m unittest test_train_106 test_env_106 test_rollout_106 test_cold_104
python -B sim/test_107.py
g++ -std=c++11 -O2 -DMODEL_106 -DMODEL_107 -DFIXED_PHASE_104 -DASSIST_107R1 -DASSIST_107R2 -Isrc -Itest/host test/host/test107r2.cpp -o test107r2.exe
.\test107r2.exe
```

按需选择下面的入口。每次训练使用新目录，导出文件与实机权重分开保存。训练参数、分阶段运行和恢复方法见[训练指南](docs/RETRAIN.md)。

```powershell
# 用随包学生重新导出并核对三个实机版本
python -B training/run.py verify
# 048 与 055-final 共用的航向策略
python -B training/run.py heading --out experiments/heading
# 从随包的 106 教师开始，完成 107 续训、蒸馏、导出和评测
python -B training/run.py 107 --out experiments/107
# 从随机初始化开始，先训练 106，再用新选出的教师执行后续阶段
python -B training/run.py 106 --out experiments/full
```

如只需从随包的 107 教师蒸馏，运行 `python -B training/run.py distill --out experiments/student`。MuJoCo 回放使用由实测数据提取的[采样间隔](sim/intervals.npz)，不依赖原始串口记录。

## 权利声明

本项目的自研代码、自有模型权重及原创文档保留所有权利，未授予开源许可。第三方材料适用各自的许可条款。

## 来源

外壳使用 [StackForce 双轮足项目](https://gitee.com/StackForce/bipedal_wheeled_robot) 提供的 STL 自行 3D 打印。沿用范围仅限外壳，未采用其开发板或电子系统。本包不分发 STL。上游 [Apache-2.0 许可](https://gitee.com/StackForce/bipedal_wheeled_robot/blob/master/LICENSE) 适用于上游材料。

SBUS 源码保留 Bolder Flight Systems 的 MIT 许可和版权声明。PlatformIO 按构建配置安装 SimpleFOC 和 Arduino 框架。本包不包含预编译固件、设备绑定脚本或串口原始记录。
