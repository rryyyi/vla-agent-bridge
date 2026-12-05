<div align="center">

# vla-agent-bridge

**Production-Ready Engineering Bridge & Safety Guardrails for VLA Model Deployment**

面向具身智能落地的 VLA 工程集成桥梁：从多模态观测、模型推理到安全执行与异常恢复。

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Inference-EE4C2C?logo=pytorch&logoColor=white)](src/vla_bridge/mini_vla.py)
[![Embodied AI](https://img.shields.io/badge/Embodied_AI-Vision--Language--Action-8B5CF6)](src/vla_bridge/adapters.py)
[![Safety Verified](https://img.shields.io/badge/Safety_Verified-Synthetic_Tests-22C55E)](tests/test_safety.py)
[![Pytest](https://img.shields.io/badge/Pytest-Tested-0A9EDC?logo=pytest&logoColor=white)](tests)
[![Docker](https://img.shields.io/badge/Docker-CPU_Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![CI](https://github.com/rryyyi/vla-agent-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/rryyyi/vla-agent-bridge/actions/workflows/ci.yml)

[English](README.md) · [简体中文](README_ZH.md) · [实测指标](assets/metrics.json) · [执行 Trace](assets/demo_trace.json)

</div>

项目将 VLA 模型输出转换为具有明确数据契约、独立视觉校验、运动路径检查和异常恢复流程的执行命令。内置 **MiniVLAModel** 真实执行 CNN 视觉编码、Token 指令编码、Cross-Attention 融合，以及七维连续动作与置信度预测，随包提供使用模拟示教训练的小型权重。安装依赖后，无需 GPU、API Key、在线模型下载或外部仿真服务即可运行。

这是可运行的部署工程参考项目。顶部定位表达工程目标，**模拟器与合成安全测试不代表真实机器人生产安全认证**。接入硬件时仍需完成机器人专属的逆运动学、动力学、碰撞几何、置信度校准和保护停机验证。

## Closed-Loop VLA Deployment Architecture

```mermaid
flowchart LR
    S["Sensors 传感器<br/>RGB + Proprioception / PLC"] --> O["观测契约校验<br/>图像 + 对齐时序 + 指令"]
    O --> V["VLA Adapter · PyTorch<br/>CNN + Token + Cross-Attention"]
    V --> G{"Grounding & Confidence Check<br/>目标 / 注意力 / 时效 / PLC"}
    G -->|通过| K{"Kinematic Safety Filter<br/>边界 / 速度 / 整段路径碰撞"}
    K -->|安全动作| E["Actuator Execution<br/>带确认截止时间的执行"]
    E -->|状态读回| M["闭环状态机<br/>接近 → 抓取 → 抬升 → 搬运 → 下降 → 释放"]
    M --> S
    E -->|超时或异常| R["Rollback<br/>恢复 + 状态确认"]
    R -->|恢复确认且超时重试预算足够| E
    R -->|恢复无法确认| H["Emergency Stop / Halt"]
    G -->|拒绝| H
    K -->|阻断| H
    V -.-> T["JSON Trace + CPU 分阶段耗时"]
    E -.-> T
    R -.-> T
```

| 模块边界 | 数据与约束 | 失败行为 |
| :-- | :-- | :-- |
| 多模态观测 | CPU 浮点 RGB `[3,H,W]`，范围 `[0,1]`；关节/状态 `[T,7]`；PLC `[T,4]`；单调时间戳 | 拒绝维度错误、非有限数值和空指令；拦截过期观测与 PLC 互锁 |
| 模型输出 | 批量输入 `[B,3,64,64]`、`[B,L]`、`[B,7]`；适配器返回 `ActionChunk` | 明确报错，不悄悄回退到随机权重 |
| 动作空间 | `[K,7]`：`dx,dy,dz,droll,dpitch,dyaw,gripper`；米、弧度、绝对夹爪 `[0,1]` | 每轮只执行首个动作，再读取传感器重新推理 |
| Grounding | 独立红色目标检测 + 模型空间注意力重合度 + 置信度阈值 `0.65` | 目标缺失、注意力不一致或低置信度时停机 |
| 物理安全 | 工作空间 `[0,1] × [0,1] × [0.025,0.65] m`；位移范数 `≤0.04 m`；旋转向量范数 `≤0.8 rad/s × dt` | 边界与速度裁剪；对工具半径膨胀后的 AABB 做整段路径碰撞检测 |
| 执行与恢复 | `observe / execute(timeout_s) / snapshot / restore / emergency_stop` | 失败后恢复并确认；仅对超时重试；恢复失败立即停机 |

PLC 四列分别为 **ready、emergency-stop、attached、fault-code**。演示中的七维本体状态是末端笛卡尔位姿和夹爪，并非真实旋转关节角；硬件适配器应负责关节到末端的映射与相机标定。故障码列可供设备专属互锁使用。

## Visual Demonstrations

### 三维安全抓放轨迹

![真实 VLA 闭环轨迹与危险消融实验](assets/vla_3d_trajectory.png)

青色为实际执行的闭环轨迹，抬升后越过红色禁区。红色虚线来自**独立的真实模型消融实验**：从抓取点直接请求放置，同时关闭抬升阶段互锁和碰撞过滤。其中 4 个动作建议会触发正常安全过滤器。安全过滤器负责阻断危险动作，状态机提供可通行的搬运阶段路径。

### 多帧视觉定位与注意力

![RGB 图像、真实 Cross-Attention 热力图与独立目标框](assets/visual_grounding_overlay.png)

六帧 RGB 观测叠加模型实际输出的 `8×8` 空间注意力。绿色定位框与关键点来自独立的模拟器颜色检测器。注意力用于诊断和一致性校验，不能单独证明真实场景下的语义理解正确。

### 延迟、置信度与闭环收敛

![CPU 延迟分解和闭环置信度与距离曲线](assets/latency_confidence_profile.png)

实测环境：Windows 11、Intel Family 6 Model 198、Python 3.14.4、PyTorch 2.11.0，**CPU 单线程**。排除前 5 个热身动作；Trace 包含 1 次注入的部分执行超时。完整环境信息与精确数字见 [metrics.json](assets/metrics.json)。耗时会随机器和运行负载变化，热动作步骤计时不包含 PyTorch 进程导入与 RGB 渲染。

<!-- METRICS_START -->
| 实测项目 | 结果 |
| :-- | --: |
| Visual Encode 平均耗时 | 0.351 ms |
| Cross-Attention Fusion 平均耗时 | 0.200 ms |
| Action + Confidence Decode 平均耗时 | 0.114 ms |
| Grounding + Safety Check 平均耗时 | 0.351 ms |
| 热动作步骤 P50 / P95 | 1.206 / 1.377 ms |
| 安全动作数 / 已确认回滚数 | 49 / 1 |
| 最终物体到放置目标距离 | 2.03 cm |
| 合成危险样本拦截率 | 200 / 200（100%） |
| 合成正常样本误拦截率 | 0 / 200（0%） |
<!-- METRICS_END -->

“拦截”包括**安全修正和完全阻断**。危险样本包含超速、越界、碰撞、低置信度四类，每类 50 个；另有穿越薄禁区的整段路径测试。这些是可复现的合成测试结果，不是实际事故率估计。模型置信度学习的是合成场景下的目标可见性，在简单场景中接近 1，**未校准为真实环境中的认知不确定性**。为安全抬升时，末端到最终放置目标的距离可能暂时增加。

## Quick Start & Verification

```bash
git clone https://github.com/rryyyi/vla-agent-bridge.git
cd vla-agent-bridge
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell 使用：.venv\Scripts\Activate.ps1

# 推荐安装 CPU 版 PyTorch：
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"

# 按要求依次运行验收：
pytest -v
python scripts/generate_visuals.py
vla-bridge demo --inject-timeout --trace artifacts/trace.json
vla-bridge safety
vla-bridge profile
```

也可使用 `python -m vla_bridge.cli demo`。CLI 输出 JSON，执行失败时返回非零退出码。默认 `--threads 1`；库本身不全局修改 PyTorch 线程数。运行阶段可离线，首次安装依赖仍需网络或本地包缓存。

生成脚本每次通过真实模型推理重建三张 **220 DPI PNG**、`assets/demo_trace.json` 和 `assets/metrics.json`。查看轨迹：`python -m webbrowser assets/vla_3d_trajectory.png`；Windows 可使用 `start assets\vla_3d_trajectory.png`。

```bash
# Docker：CPU PyTorch、非 root 用户、内置模型权重
docker build -t vla-agent-bridge .
docker run --rm vla-agent-bridge
docker run --rm vla-agent-bridge safety
docker run --rm vla-agent-bridge profile

# 静态检查与打包
ruff check src scripts tests
mypy src/vla_bridge
python -m build
```

需要保留容器 Trace 时，将可写目录挂载到 `/app/artifacts`。CI 覆盖 Python 3.11–3.13、测试、静态检查、图表生成、CLI 与 Docker 构建运行，并上传图表与 Trace。静态 Safety Verified 徽章链接到合成测试；CI 徽章反映 GitHub 实际执行状态。

## How to Plug In Real VLA Models

继承 `BaseVLAAdapter`，将模型专属处理留在适配器边界。下面约 20 行的示例接收**已经加载好的推理后端**，并不假设 OpenVLA、Octo 和私有模型具有相同原生 API。

```python
from collections.abc import Callable
import torch
from vla_bridge import ActionChunk, BaseVLAAdapter, MultiModalObservation

class CheckpointAdapter(BaseVLAAdapter):
    def __init__(self, infer: Callable, mean: torch.Tensor,
                 std: torch.Tensor) -> None:
        self.infer, self.mean, self.std = infer, mean, std

    @torch.inference_mode()
    def predict(self, observation: MultiModalObservation) -> ActionChunk:
        # infer 包装 OpenVLA.predict_action、Octo.sample_actions 或私有模型；
        # 约定返回归一化 [K,7] 和可信的置信度 [K]。
        normalized, confidence = self.infer(
            rgb=observation.rgb, instruction=observation.instruction,
            proprioception=observation.joints, plc=observation.plc,
        )
        actions = normalized.detach().cpu().float() * self.std + self.mean
        # 在这里完成坐标系、旋转约定与绝对夹爪状态转换。
        return ActionChunk(actions=actions, confidence=confidence.detach().cpu())
```

接入：`ClosedLoopVLAController(adapter, actuator, safety=...)`。可执行的 `OpenVLAAdapter`、`QwenVLAdapter` 注入模板见 [adapters.py](src/vla_bridge/adapters.py)。Qwen-VL 需要另行训练的动作头或严格动作解码器；自然语言文本不能直接发送给执行器。没有可靠置信度输出的模型，应提供经过验证的有效性/不确定性估计器。仅在具有兼容空间映射时设置 `attention`；缺少注意力图时仍执行独立目标检测。

真实硬件接入需要完成以下边界工作：

1. 使用标定后的检测/分割与三维关联替换红色掩膜检测器；当前检测器仅理解模拟 RGB。
2. 显式转换时间戳、关节历史、坐标系与动作归一化统计。MiniVLA 仅支持五种短阶段指令和固定放置点 `(0.78,0.62,0.045)`，没有任意自然语言任务泛化能力。
3. 执行器驱动必须真正执行确认截止时间。Python 的 `timeout_s` 参数本身无法中断不合作的阻塞硬件调用。
4. `restore` 在硬件上意味着经过验证的补偿运动，并应读取真实机器人与物体状态。恢复 Python 变量无法撤销物理移动、掉落或失效抓取；无法确认恢复时应停机。
5. 增加机器人专属逆运动学、自碰撞、负载、动力学、故障码与认证急停约束。演示仅包含运动学、末端/工具半径碰撞与有限配置噪声，不含接触动力学。

## 模型训练与可复现性

模型由三层轻量 CNN、32 维 Token Embedding、双头 Cross-Attention、可学习空间位置编码、状态条件七维动作头和独立置信度头组成。动作头预测七个通道，闭环阶段互锁会覆盖夹爪状态，并在抓取/释放时保持位姿。训练时使用模拟目标网格监督注意力，详见 [训练元数据](src/vla_bridge/checkpoints/mini_vla.json)。

```bash
# 可选：从零离线重新训练，无需下载数据
python scripts/train_mini.py --steps 1400
pytest -v
python scripts/generate_visuals.py
```

训练使用有种子的合成 RGB 与笛卡尔示教，seed=7、batch=64、更新 1,400 次。固定种子支持同一软件环境中的复现，不保证跨 PyTorch 版本/平台逐比特相同。权重作为 package data 打包进 wheel，安装后从源码目录外运行也可加载。

## 工程目录

```text
src/vla_bridge/
  schemas.py       # 多模态观测与 ActionChunk 的 Pydantic 校验
  adapters.py      # BaseVLAAdapter 与 OpenVLA / Qwen-VL 模板
  mini_vla.py      # 真实 PyTorch 前向、注意力与计时
  grounding.py     # 独立目标定位、注意力、置信度与 PLC 校验
  safety.py        # 工作空间、速度与整段 AABB 碰撞检测
  sim_env.py       # RGB、夹爪附着、噪声、部分执行超时
  controller.py    # 闭环状态机、有限重试、确认回滚与 Trace
  cli.py           # demo / safety / profile
  checkpoints/     # 合成示教训练权重与元数据
scripts/           # 可复现训练与真实推理图表生成
tests/             # 模型、安全、控制器与 CLI 行为测试
assets/            # 真实生成的 PNG、指标与完整执行 Trace
```

测试覆盖批量维度、确定性与图文条件输入、无效数据、整段碰撞、低置信度、注意力不一致、多种子抓放收敛、部分执行回滚、重试耗尽、恢复失败、意外执行器异常和 CLI JSON 输出。项目与合成训练权重均采用 **MIT License**。
