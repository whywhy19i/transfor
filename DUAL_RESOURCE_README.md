# 双资源约束柔性作业车间调度 (Dual-Resource FJSP) 完整运行指南

本文档提供从零开始运行双资源 FJSP 环境的完整流程，涵盖数据生成、模型训练、模型测试三个阶段。

---

## 目录

1. [环境准备](#1-环境准备)
2. [项目结构概览](#2-项目结构概览)
3. [双资源概念说明](#3-双资源概念说明)
4. [Step 1: 数据生成](#4-step-1-数据生成)
5. [Step 2: 模型训练](#5-step-2-模型训练)
6. [Step 3: 模型测试](#6-step-3-模型测试)
7. [配置系统详解](#7-配置系统详解)
8. [常用配置模板](#8-常用配置模板)
9. [故障排查](#9-故障排查)

---

## 1. 环境准备

### 1.1 依赖安装

```bash
# 创建 conda 环境 (推荐 Python 3.9+)
conda create -n fjsp python=3.10
conda activate fjsp

# 安装 PyTorch (根据 CUDA 版本选择)
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 安装其他依赖
pip install numpy pandas matplotlib tqdm pyyaml
```

### 1.2 验证安装

```bash
cd /path/to/FJSP-DRL-main_1
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## 2. 项目结构概览

```
FJSP-DRL-main_1/
├── config/                          # YAML 配置文件
│   ├── base/                        # 基础默认配置
│   │   ├── defaults.yaml           # 全局默认参数
│   │   ├── env_sd2.yaml            # SD2 环境配置
│   │   └── model_daniel.yaml       # DANIEL 网络配置
│   ├── train/                      # 训练配置
│   │   ├── sd2_10x5_2res_hierarchical.yaml
│   │   └── ...
│   └── test/                       # 测试配置
├── data/                           # 数据目录
│   ├── SD2/                        # 测试数据集
│   │   ├── 10x5+mix/              # 10 jobs x 5 machines
│   │   └── ...
│   └── data_train_vali/           # 验证数据集
│       └── SD2/
├── train.py                        # 训练入口
├── test_trained_model.py           # 测试入口
├── test_heuristic.py               # 启发式基线测试
├── data_utils.py                   # 数据生成工具
├── params.py                       # 参数解析系统
├── fjsp_env_dynamic.py             # 双资源环境实现
└── model/                          # 神经网络模型
    ├── PPO.py                      # 主 PPO 算法
    └── resource_ppo.py             # 资源智能体 PPO
```

---

## 3. 双资源概念说明

### 3.1 什么是双资源？

传统 FJSP 只考虑**机器资源**，每个工序选择一台机器执行。

**双资源约束**引入了**移动资源**(如工人、工具、AGV)：

1. **主资源 (机器)**: 固定位置，执行加工
2. **辅助资源 (移动资源)**: 可在机器间移动，辅助加工

### 3.2 移动资源模型

```
资源移动时间 = resource_move_base + resource_move_linear × |当前位置 - 目标机器|
```

- `resource_move_base`: 基础移动时间（固定开销）
- `resource_move_linear`: 每跨一台机器的移动系数

### 3.3 调度决策

每步调度需要做出**两个决策**：

1. **JM 决策**: 选择 (Job, Machine) 对
2. **Resource 决策**: 选择哪个资源去辅助（如果需要）

---

## 4. Step 1: 数据生成

### 4.1 双资源元数据的两种模式

**重要说明**：双资源约束有两种处理方式：

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| **动态生成** | 只生成基础 FJSP 数据，训练/测试时根据配置动态生成资源约束 | **推荐**，更灵活 |
| **预生成** | 数据生成时同时生成 `.meta.npz` 资源元数据文件 | 需要固定资源约束时 |

**动态生成的优势**：
- 同一份 FJSP 数据可以用不同的资源配置进行实验
- 训练时可以灵活调整资源数量、移动参数等
- 如果元数据中的资源数量与配置不匹配，系统会自动重新生成

### 4.2 方式一：基础数据生成（推荐）

只生成 FJSP 问题实例，资源约束在训练/测试时动态生成：

```bash
# 生成 10x5 (10 jobs, 5 machines) 的 mix 测试数据集
python data_utils.py \
    --n_j 10 \
    --n_m 5 \
    --data_suffix mix \
    --data_type test \
    --data_size 100 \
    --data_source SD2

# 生成验证数据集
python data_utils.py \
    --n_j 10 \
    --n_m 5 \
    --data_suffix mix \
    --data_type vali \
    --data_size 100 \
    --data_source SD2
```

生成的文件：`data/SD2/10x5+mix/*.fjs` (FJSP 问题实例)

训练时指定资源配置即可：
```bash
python train.py --config_path config/train/sd2_10x5_2res_hierarchical.yaml
# 配置文件中定义了 num_dynamic_resources: 2 等参数，运行时自动生成资源约束
```

### 4.3 方式二：带资源元数据的数据生成

如果需要固定的资源约束（确保每次实验使用完全相同的资源分配）：

```bash
# 生成带资源元数据的测试数据集
python data_utils.py \
    --n_j 10 \
    --n_m 5 \
    --data_suffix mix \
    --data_type test \
    --data_size 100 \
    --data_source SD2 \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --resource_init_positions 0 4 \
    --resource_move_base 5.0 \
    --resource_move_linear 2.0

# 生成带资源元数据的验证数据集
python data_utils.py \
    --n_j 10 \
    --n_m 5 \
    --data_suffix mix \
    --data_type vali \
    --data_size 100 \
    --data_source SD2 \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --resource_init_positions 0 4 \
    --resource_move_base 5.0 \
    --resource_move_linear 2.0
```

生成的文件：
- `*.fjs` - FJSP 问题实例
- `*.meta.npz` - 资源约束元数据（包含 `requires_resource`, `resource_domains` 等）

### 4.4 数据文件结构

```
data/
├── SD2/                           # 测试数据
│   └── 10x5+mix/
│       ├── 10x5+mix_001.fjs      # FJSP 实例
│       ├── 10x5+mix_001.meta.npz # 资源元数据 (可选)
│       └── ...
└── data_train_vali/               # 验证数据
    └── SD2/
        └── 10x5+mix/
            └── ...
```

### 4.5 不同规模的数据生成

```bash
# 15x10 基础数据
python data_utils.py --n_j 15 --n_m 10 --data_suffix mix --data_type test --data_source SD2
python data_utils.py --n_j 15 --n_m 10 --data_suffix mix --data_type vali --data_source SD2

# 20x10 基础数据
python data_utils.py --n_j 20 --n_m 10 --data_suffix mix --data_type test --data_source SD2
python data_utils.py --n_j 20 --n_m 10 --data_suffix mix --data_type vali --data_source SD2

# 30x10 基础数据
python data_utils.py --n_j 30 --n_m 10 --data_suffix mix --data_type test --data_source SD2
python data_utils.py --n_j 30 --n_m 10 --data_suffix mix --data_type vali --data_source SD2
```

---

## 5. Step 2: 模型训练

### 5.1 使用配置文件训练（推荐）

```bash
# 训练 10x5 双资源层级模型
python train.py --config_path config/train/sd2_10x5_2res_hierarchical.yaml
```

### 5.2 命令行参数训练

```bash
python train.py \
    --n_j 10 \
    --n_m 5 \
    --data_suffix mix \
    --data_source SD2 \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --resource_init_positions 0 4 \
    --resource_move_base 5.0 \
    --resource_move_linear 2.0 \
    --hierarchical_mode true \
    --enable_resource_decision true \
    --resource_curriculum true \
    --resource_curriculum_warmup 50 \
    --max_updates 3000 \
    --num_envs 20 \
    --lr 0.0003 \
    --seed_train 300
```

### 5.3 训练配置文件示例

完整的 `config/train/sd2_10x5_2res_hierarchical.yaml`:

```yaml
include:
  - ../base/defaults.yaml
  - ../base/env_sd2.yaml
  - ../base/model_daniel.yaml

# 问题规模
n_j: 10
n_m: 5
data_suffix: mix

# 双资源配置
num_dynamic_resources: 2
enable_dynamic_resource: true
resource_move_base: 5.0
resource_move_linear: 2.0
resource_init_positions: [0, 4]  # 资源初始位置

# 层级多智能体配置
hierarchical_mode: true
enable_resource_decision: true
resource_policy: joint
resource_curriculum: true            # 课程学习
resource_curriculum_warmup: 50       # 预热迭代数

# Resource Agent 参数
resource_agent_hidden_dim: 64
resource_agent_num_layers: 2
resource_agent_lr: 0.0003
resource_reward_coef: 0.15
resource_adv_mix_coef: 0.4
resource_extra_global_feats: 4

# 训练参数
max_updates: 3000
num_envs: 20
validate_timestep: 10
reset_env_timestep: 20

# PPO 参数
lr: 0.0003
gae_lambda: 1.0
minibatch_size: 1024
k_epochs: 4
entloss_coef: 0.01

# 输出标识
log_tag: sd2_10x5_2res_hierarchical
model_suffix: +2res
```

### 5.4 使用配置覆盖

```bash
# 覆盖配置文件中的参数
python train.py \
    --config_path config/train/sd2_10x5_2res_hierarchical.yaml \
    --config_overrides seed_train=42 max_updates=5000 lr=0.0001
```

### 5.5 训练输出

训练完成后，模型保存在：

```
trained_network/SD2/
├── 10x5+mix+2res/                # 模型目录
│   ├── policy.pth               # JM Agent 权重
│   ├── resource_policy.pth      # Resource Agent 权重
│   └── run_command.txt          # 运行命令记录
└── 10x5+mix+2res.pth            # 兼容性权重文件
```

训练日志保存在：

```
train_log/SD2/
├── reward_10x5+mix+2res.txt      # 奖励曲线
└── valiquality_10x5+mix+2res.txt # 验证 makespan 曲线
```

### 5.6 监控训练进度

训练过程中会输出：

```
Episode 100   reward: -0.85   makespan: 325.40   Mean_loss: 0.00123456,  training time: 2.34
The validation quality is: 312.5 (best : 312.5)
Validation diagnostics → res_delay_ratio: 0.234, mch_wait_ratio: 0.766, totals (norm): res=12.34, mch=45.67
```

- `reward`: 平均奖励（越高越好）
- `makespan`: 当前训练实例的完工时间
- `validation quality`: 验证集上的平均 makespan（越低越好）
- `res_delay_ratio`: 资源延迟占比
- `mch_wait_ratio`: 机器等待占比

---

## 6. Step 3: 模型测试

### 6.1 基本测试（Greedy 策略）

```bash
python test_trained_model.py \
    --data_source SD2 \
    --test_data 10x5+mix \
    --test_model 10x5+mix+2res \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --hierarchical_mode true \
    --enable_resource_decision true
```

### 6.2 采样策略测试

```bash
python test_trained_model.py \
    --data_source SD2 \
    --test_data 10x5+mix \
    --test_model 10x5+mix+2res \
    --test_mode true \
    --sample_times 100 \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --hierarchical_mode true \
    --enable_resource_decision true
```

### 6.3 生成甘特图

```bash
python test_trained_model.py \
    --data_source SD2 \
    --test_data 10x5+mix \
    --test_model 10x5+mix+2res \
    --generate_gantt true \
    --gantt_instances 5 \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --hierarchical_mode true \
    --enable_resource_decision true
```

甘特图保存在: `gantt_results/testing/SD2/10x5+mix/`

### 6.4 启发式基线对比

```bash
python test_heuristic.py \
    --data_source SD2 \
    --test_data 10x5+mix \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --test_method SPT LPT MOPNR MOPR
```

### 6.5 泛化性测试

在不同规模的数据上测试同一模型：

```bash
# 用 10x5 模型测试 15x10 数据
python test_trained_model.py \
    --data_source SD2 \
    --test_data 15x10+mix \
    --test_model 10x5+mix+2res \
    --n_j 15 \
    --n_m 10 \
    --enable_dynamic_resource true \
    --num_dynamic_resources 5 \
    --hierarchical_mode true \
    --enable_resource_decision true
```

### 6.6 测试输出

测试结果保存在：

```
test_results/SD2/10x5+mix/
├── Result_DANIELG+10x5+mix+2res_10x5+mix.npy  # Greedy 结果
└── Result_DANIELS+10x5+mix+2res_10x5+mix.npy  # Sampling 结果
```

---

## 7. 配置系统详解

### 7.1 配置继承机制

配置文件支持 `include` 继承：

```yaml
# 子配置会继承并覆盖父配置
include:
  - ../base/defaults.yaml      # 第一层：全局默认
  - ../base/env_sd2.yaml       # 第二层：环境配置
  - ../base/model_daniel.yaml  # 第三层：模型配置

# 当前文件的配置会覆盖继承的配置
n_j: 20
n_m: 10
```

### 7.2 关键参数说明

#### 环境参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `n_j` | Job 数量 | 10 |
| `n_m` | Machine 数量 | 5 |
| `data_suffix` | 数据集类型 (mix/nf) | mix |
| `enable_dynamic_resource` | 启用移动资源 | true |
| `num_dynamic_resources` | 移动资源数量 | 3 |
| `resource_init_positions` | 资源初始位置 | [1, 3, 5] |
| `resource_move_base` | 基础移动时间 | 5.0 |
| `resource_move_linear` | 移动系数 | 2.0 |
| `enable_job_movement` | 启用 Job 移动约束 | true |
| `job_move_base` | Job 移动基础时间 | 2.0 |
| `job_move_linear` | Job 移动系数 | 1.0 |

#### 层级多智能体参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `hierarchical_mode` | 启用双智能体架构 | false |
| `enable_resource_decision` | 外部资源决策 | false |
| `resource_curriculum` | 课程学习 | false |
| `resource_curriculum_warmup` | 预热迭代数 | 0 |
| `resource_agent_lr` | 资源智能体学习率 | 0.0003 |
| `resource_adv_mix_coef` | 优势混合系数 | 0.5 |
| `resource_extra_global_feats` | 额外全局特征数 | 0 |

#### 训练参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `max_updates` | 最大训练迭代数 | 1000 |
| `num_envs` | 并行环境数量 | 20 |
| `lr` | 学习率 | 0.0003 |
| `gamma` | 折扣因子 | 1.0 |
| `gae_lambda` | GAE 参数 | 0.98 |
| `k_epochs` | PPO 更新轮数 | 4 |
| `entloss_coef` | 熵损失系数 | 0.01 |
| `minibatch_size` | 小批量大小 | 1024 |
| `validate_timestep` | 验证间隔 | 10 |
| `reset_env_timestep` | 环境重置间隔 | 20 |

---

## 8. 常用配置模板

### 8.1 小规模快速验证 (10x5, 2 资源)

```yaml
# config/train/quick_test.yaml
include:
  - ../base/defaults.yaml

n_j: 10
n_m: 5
num_dynamic_resources: 2
resource_init_positions: [0, 4]
enable_dynamic_resource: true
hierarchical_mode: true
enable_resource_decision: true
max_updates: 500
num_envs: 10
validate_timestep: 50
```

运行: `python train.py --config_path config/train/quick_test.yaml`

### 8.2 中等规模 (20x10, 5 资源)

```yaml
# config/train/sd2_20x10_5res.yaml
include:
  - ../base/defaults.yaml

n_j: 20
n_m: 10
num_dynamic_resources: 5
resource_init_positions: [0, 2, 4, 6, 8]
enable_dynamic_resource: true
hierarchical_mode: true
enable_resource_decision: true
resource_curriculum: true
resource_curriculum_warmup: 100
max_updates: 5000
num_envs: 20
model_suffix: +5res
```

### 8.3 大规模 (40x10, 5 资源)

```yaml
# config/train/sd2_40x10_5res.yaml
include:
  - ../base/defaults.yaml

n_j: 40
n_m: 10
num_dynamic_resources: 5
resource_init_positions: [0, 2, 4, 6, 8]
enable_dynamic_resource: true
hierarchical_mode: true
enable_resource_decision: true
resource_curriculum: true
resource_curriculum_warmup: 200
max_updates: 10000
num_envs: 20
minibatch_size: 2048
model_suffix: +5res
```

---

## 9. 故障排查

### 9.1 CUDA 内存不足

```bash
# 减少并行环境数量
python train.py --config_path ... --config_overrides num_envs=10

# 减小批量大小
python train.py --config_path ... --config_overrides minibatch_size=512
```

### 9.2 找不到数据文件

```bash
# 检查数据路径
ls data/SD2/10x5+mix/
ls data/data_train_vali/SD2/10x5+mix/

# 重新生成数据
python data_utils.py --n_j 10 --n_m 5 --data_suffix mix --data_type test
python data_utils.py --n_j 10 --n_m 5 --data_suffix mix --data_type vali
```

### 9.3 模型加载失败

```bash
# 检查模型文件
ls trained_network/SD2/

# 确保模型名称匹配
python test_trained_model.py --test_model 10x5+mix+2res  # 不包含 .pth 后缀
```

### 9.4 资源配置不匹配

如果训练时使用 2 个资源，测试时也必须使用 2 个资源：

```bash
# 错误：资源数量不匹配
python test_trained_model.py --num_dynamic_resources 3 --test_model 10x5+mix+2res

# 正确：资源数量匹配
python test_trained_model.py --num_dynamic_resources 2 --test_model 10x5+mix+2res
```

### 9.5 验证 makespan 不下降

- 检查 `resource_curriculum_warmup` 是否过大
- 尝试增加 `max_updates`
- 检查学习率是否过大或过小

---

## 快速开始示例

### 完整流程脚本

```bash
#!/bin/bash
# 完整的双资源 FJSP 训练-测试流程

# 1. 生成数据（基础 FJSP 数据，资源约束在训练时动态生成）
echo "=== Step 1: 生成数据 ==="
python data_utils.py \
    --n_j 10 --n_m 5 \
    --data_suffix mix \
    --data_type test \
    --data_size 100 \
    --data_source SD2

python data_utils.py \
    --n_j 10 --n_m 5 \
    --data_suffix mix \
    --data_type vali \
    --data_size 100 \
    --data_source SD2

# 2. 训练模型（配置文件中指定双资源参数）
echo "=== Step 2: 训练模型 ==="
python train.py --config_path config/train/sd2_10x5_2res_hierarchical.yaml

# 3. 测试模型
echo "=== Step 3: 测试模型 ==="
python test_trained_model.py \
    --data_source SD2 \
    --test_data 10x5+mix \
    --test_model 10x5+mix+2res \
    --enable_dynamic_resource true \
    --num_dynamic_resources 2 \
    --hierarchical_mode true \
    --enable_resource_decision true \
    --generate_gantt true \
    --gantt_instances 3

echo "=== 完成！==="
echo "模型保存位置: trained_network/SD2/"
echo "测试结果位置: test_results/SD2/"
echo "甘特图位置: gantt_results/testing/"
```

保存为 `run_dual_resource.sh` 并运行：

```bash
chmod +x run_dual_resource.sh
./run_dual_resource.sh
```

---

## 联系方式

如有问题，请参考项目主 README 或提交 Issue。
