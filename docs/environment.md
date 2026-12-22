# 运行环境

v6 的训练、采样、评测和分析共享一个 `patient-rsi` 环境。[训练入口](../patientrsi/train.py)使用 TRL 1.17.1 的三个 Trainer。

| 训练方法 | TRL 类 |
|---|---|
| SFT | `SFTTrainer` |
| DPO | `DPOTrainer` |
| Vanilla GRPO、Paired GRPO 及在线消融 | `GRPOTrainer` |

[环境规格](../environment.yml)固定 Python 3.11、cuda-nvcc 13.0 和 ninja。[依赖锁](../requirements-runtime.lock.txt)记录 torch 2.11.0、Transformers 5.5.4、PEFT 0.20.0、TRL 1.17.1、vLLM 0.22.1 等包的版本。

## 建立与检查

从项目根目录执行。首次运行前检查 [configs/base.yaml](../configs/base.yaml) 中的 `raid`、`conda` 和 `gpus`。训练与推理还需要相应的模型和合成数据，详见[实验记录](experiment/2026-12-21_acl.md)。

```bash
bash scripts/setup_envs.sh
source scripts/env.sh
export CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
export CUDA_VISIBLE_DEVICES=""
readlink -f "$OCD_PY" "$LD_PRELOAD" "$CUDA_HOME"
bash scripts/check.sh
bash scripts/acl.sh cpu --help
```

[安装脚本](../scripts/setup_envs.sh)在项目 RAID 的 `envs/patient-rsi` 下建环境，已有环境会直接复用。缓存写入 `cache/`，已安装版本写入 `envs/patient-rsi.freeze.txt`。[环境入口](../scripts/env.sh)导出环境前缀 `OCD_RUNTIME_ENV` 和解释器 `OCD_PY`。

## 历史兼容

`configs/base.yaml` 中的 `envs.sft` 属于已锁定实验的配置哈希。保留该值是为了核验原实验。v6 无需安装或加载旧环境。旧版依赖和代码位置见[历史归档](archive.md)。
