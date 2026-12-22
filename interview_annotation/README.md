# 从真实会谈导出患者回复

此目录仅用于早期研究的私有数据处理。当前 v6 训练使用合成数据，入口见[项目首页](../README.md)。

早期研究用 6 位患者的 2,780 条真实回复做冷启动，另有 1 位患者的 101 条留出回复。每条输入包含患者的起始画像和病例事实（L3）、这场会谈开始时的基线（L2）、最近三个完整医患交互以及当前医生提问。监督目标是紧随其后的患者原话。

## 离线重建

从项目根目录运行。将输出目录换成该项目 RAID 下的新目录。

```bash
python interview_annotation/prepare_sft_data.py \
  --complete-patients-only \
  --split-from patient_sft/outputs/s0_response_sft_history3/split_manifest.json \
  --output-dir /raid/home/CAMCA/yz646/virtual_clinic/virtual_patient/data/response-only-rebuild
```

导出器按冻结的患者划分读取原始会谈、已分角色的发言、患者画像和会谈基线。它检查会谈顺序、来源哈希、背景对应的起始片段及患者间拆分，生成训练和留出 JSONL，并保存每条回复及上下文的核验信息。[导出代码](prepare_sft_data.py)

## 准备新的起始背景

`scripts/run_all.sh` 可为新的会谈数据分离说话人、提取患者及会谈起始背景，再导出回复。先使用 `--dry-run` 查看范围。处理已有数据使用上面的离线重建命令。原始访谈和导出的逐条回复均存放在私有目录。[入口参数](scripts/label.py)
