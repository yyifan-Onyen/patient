# 运行环境

训练、采样、评测和分析用 `patient-verl` 环境，只有 DPO 用 `patient-rsi`。两个环境除训练框架外版本相同：Python 3.11、torch 2.11.0、Transformers 5.5.4、PEFT 0.20.0、vLLM 0.22.1。

| 环境 | 用途 | 规格 | 依赖锁 |
|---|---|---|---|
| `patient-verl` | SFT、GRPO（verl 0.10.0），采样、评测、分析 | [environment-verl.yml](../environment-verl.yml) | [requirements-verl.lock.txt](../requirements-verl.lock.txt) |
| `patient-rsi` | DPO（TRL 1.17.1） | [environment.yml](../environment.yml) | [requirements-runtime.lock.txt](../requirements-runtime.lock.txt) |

分成两个环境，是因为 verl 没有 DPO，而它一旦发现 TRL 就会导入 1.17.1 已删除的类。[scripts/patient.sh](../scripts/patient.sh) 按任务自动选环境。

verl 官方搭配的是 vLLM 0.34。我们沿用 0.22.1，保证训练和评测的采样器一致。为此采样引擎自己读底座权重（`load_format=auto`），训练中只同步 LoRA。

Ray 和 verl 的 socket 写在 `/tmp`。`scripts/patient.sh` 用用户命名空间给每个任务挂一个私有的 `/tmp`，实际位置在项目 RAID 的 `tmp/run-*`，任务成功后删除。

## 建立与检查

从项目根目录执行。首次运行前检查 [configs/base.yaml](../configs/base.yaml) 中的 `raid`、`conda` 和 `gpus`。训练与推理还需要相应的模型和合成数据，详见[实验记录](experiment/2026-12-30_reaction.md)。

```bash
bash scripts/setup_envs.sh patient-verl
bash scripts/setup_envs.sh patient-rsi
source scripts/env.sh
export CUDA_HOME="$OCD_RUNTIME_ENV" LD_PRELOAD="$OCD_RUNTIME_ENV/lib/libstdc++.so.6"
export PATH="$OCD_RUNTIME_ENV/bin:/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin"
export CUDA_VISIBLE_DEVICES=""
readlink -f "$OCD_PY" "$LD_PRELOAD" "$CUDA_HOME"
bash scripts/check.sh
bash scripts/patient.sh 4b cpu --help
```

[安装脚本](../scripts/setup_envs.sh)在项目 RAID 的 `envs/` 下建环境，已有环境会直接复用。缓存写入 `cache/`，已安装版本写入 `envs/<环境>.freeze.txt`。[环境入口](../scripts/env.sh)导出环境前缀 `OCD_RUNTIME_ENV` 和解释器 `OCD_PY`。

## 历史兼容

`configs/base.yaml` 中的 `envs.sft` 属于已锁定实验的配置哈希。保留该值是为了核验原实验。v6 无需安装或加载旧环境。旧版依赖和代码位置见[历史归档](archive.md)。
