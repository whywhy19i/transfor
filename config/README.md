# 配置体系说明

本目录提供 YAML 驱动的实验配置，可通过 `--config_path` 与 `--config_overrides` 直接注入到
`params.py`。结构如下：

```
config/
├── base/          # 全局默认项，建议少改
├── variants/      # 功能开关或消融项
├── train/         # 训练入口配置，组合 base + variants
├── test/          # 测试入口配置
└── schema/        # 可选的参数校验（当前留空）
```

## 使用示例

- 基线训练：
  ```bash
  python train.py --config_path config/train/sd2_mix_baseline.yaml
  ```
- 带资源策略：
  ```bash
  python train.py --config_path config/train/sd2_mix_resource_joint.yaml
  ```
- 消融或新实验：
  ```bash
  python train.py \
    --config_path config/train/sd2_mix_baseline_entropy_decay.yaml \
    --config_overrides max_updates=1600 seed_train=42
  ```

## 新增配置

- `variants/no_job_movement.yaml`：关闭工件转移与动态资源，用于 baseline 对照。
- `variants/joint_resource_rl.yaml`：启用资源决策，结合 `train/sd2_mix_resource_joint*.yaml` 可快速复现实验。
- `variants/hierarchical_multi_agent.yaml`：打开层级多智能体模式（任务代理 + 资源代理）。
- `train/sd2_mix_baseline_entropy_decay.yaml`：演示基线 + 熵衰减调参。
- `train/sd2_mix_resource_joint_no_curriculum.yaml`：不使用课程学习的资源策略版本。
- `train/sd2_mix_hierarchical.yaml`：启用层级多智能体（作业-机器 + 资源）架构的默认入口。
- `test/sd2_mix_no_job_movement.yaml`：与消融训练相配套的测试入口。
- `test/sd2_mix_hierarchical.yaml`：层级策略评估配置，加载双模型并输出甘特图。

配置文件之间通过 `include` 递归合并，后加载的键会覆盖前者。任何 CLI 参数都可以
通过 YAML 设定，再用 `--config_overrides` 做临时修改，确保 baseline 与拓展实验
共存且可追踪。
