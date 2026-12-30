# legacy/v6

2026-12-21 到 2026-12-30 01:00 的研究代码，原样归档。包括旧的训练入口 `patientrsi/`、分析脚本 `analysis/`、已暂停的 `binding/`、对应的配置、启动脚本和测试。[实验记录](../../docs/experiment/2026-12-28_cross.md)里的命令在本目录下运行：

```bash
cd legacy/v6 && source ../../scripts/env.sh && export PYTHONPATH="$PWD:$OCD_REPO"
PATIENT_CONFIG=eight.yaml "$OCD_PY" -m analysis.verdict
```

当前研究只用仓库根目录的 `patientrsi/` 和 `analysis/`。这里的方法名 `vanilla` 指只用反应奖励的 GRPO，在新代码里叫 `reaction`。`balanced` 对应 `identity`，`sum50_75` 对应 `merged`。
