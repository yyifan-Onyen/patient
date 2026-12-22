#!/usr/bin/env bash
# CPU-only replay against existing samples and reader chunks. Creates a separate evidence directory per check.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES="" OCD_GPUS=5,6,7 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
runs="$OCD_RAID/runs/ocd_rsi"
reference="$runs/paper-20261214-567"
out="$(mktemp -d "$reference/verification.XXXXXXXX")"
echo "Checking cached evidence in $out"
export EVIDENCE="$out"
for version in original explicit; do
    cfg=configs/counterfactual_567.yaml
    if [[ "$version" == explicit ]]; then cfg=configs/counterfactual_r5_explicit_567.yaml; fi
    for reader in "" --second; do
        name="$version$reader.json"
        "$OCD_PY" -m analysis.free_edits "$cfg" $reader > "$out/$name"
        cmp "$reference/$name" "$out/$name"
    done
done
"$OCD_PY" -m analysis.free_table > "$out/free_edits.tex"
cmp docs/paper/tables/free_edits.tex "$out/free_edits.tex"
"$OCD_PY" -m analysis.prompt_examples > "$out/reader_prompts.tex"
cmp docs/paper/figures/reader_prompts.tex "$out/reader_prompts.tex"
"$OCD_PY" -m analysis.variant_table "$out"
cmp docs/experiment/2026-12-14_grpo_variants.md "$out/2026-12-14_grpo_variants.md"
cmp docs/paper/tables/grpo_variants.tex "$out/grpo_variants.tex"
"$OCD_PY" -m analysis.variant_rewards > "$out/variant-rewards.json"
cmp "$reference/variant-rewards-final.json" "$out/variant-rewards.json"
if [[ -s docs/paper/tables/grpo_v5.tex ]]; then
    "$OCD_PY" -m analysis.v5_table --audit "$out/grpo_v5_second.json" > "$out/grpo_v5.tex"
    cmp "$reference/grpo_v5_second.json" "$out/grpo_v5_second.json"
    cmp docs/paper/tables/grpo_v5.tex "$out/grpo_v5.tex"
    cp "$runs/dev-v5-variants-20261214-567/comparison.json" "$out/grpo_v5.json"
    "$OCD_PY" -m analysis.rephrasing configs/performance.yaml --no-null > "$out/no_null_rephrasing.json"
    cmp "$reference/no_null_rephrasing.json" "$out/no_null_rephrasing.json"
fi
"$OCD_PY" -m analysis.word_edits > "$out/word_edits.json"
"$OCD_PY" -m analysis.bank_audit > "$out/bank_audit.json"
"$OCD_PY" -m analysis.text_reweight configs/performance.yaml > "$out/text_reweight.json"
"$OCD_PY" -m analysis.text_reweight configs/performance.yaml --uniform > "$out/uniform.json"
for name in word_edits bank_audit text_reweight uniform; do cmp "$reference/$name.json" "$out/$name.json"; done
"$OCD_PY" - <<'PY'
import os
from pathlib import Path
from analysis import blind_groups as blind, detail_recovery, reward_replay, stance_probe
from ocd_bench import config, store

out = Path(os.environ["EVIDENCE"])
cfg = config.load("configs/reward_replay_567.yaml")
root = Path(cfg["paths"]["runs"]) / cfg["run"]
# No worker is available to fill in absent GPU-generated ratings.
reward = reward_replay.audit(cfg, None, root)
assert store.canonical(reward) == store.canonical(store.read_json(root / "summary.json"))
store.write_json(out / "reward_replay.json", reward)
cfg = config.load("configs/blind_groups_5.yaml")
root = Path(cfg["paths"]["runs"]) / cfg["run"]
sheet, key = blind.prepare(cfg)
assert store.digest(sheet) == store.digest(store.read_json(root / "sheet.json"))
assert store.digest(key) == store.digest(store.read_json(root / "key.json"))
texts = [blind.prompt(row, swap) for row in sheet for swap in (False, True)]
answers, result = blind.analyze(cfg, sheet, key, blind.infer(cfg, texts, root))
assert store.digest(answers) == store.digest(store.read_json(root / "answers.json"))
assert store.digest(result) == store.digest(store.read_json(root / "summary.json"))
store.write_json(out / "blind.json", result)
root = root.parent / "r8-detail-dev-20261214-cpu"
reader = cfg | {"gpus": []}
cfg = config.load("configs/counterfactual_567.yaml")
cases, texts = detail_recovery.prepare(cfg)
scores = blind.infer(reader, texts, root, cpu=True)
result = detail_recovery.analyze(cases, scores, cfg["k"], cfg["bootstrap"], cfg["seed"])
assert result == store.read_json(root / "summary.json")
store.write_json(out / "detail_recovery.json", result)
for variant in ("567", "r5_explicit_567"):
    cfg = config.load(f"configs/counterfactual_{variant}.yaml")
    for arm in ("grpo", "qwen3_4b"):
        result = stance_probe.run(cfg, arm, admitted_only=True)
        name = f"{variant}-{arm}.json"
        assert result == store.read_json(out.parent / "stance-8" / name)
        store.write_json(out / name, result)
PY
bash scripts/freeze_hashes.sh > "$out/project.txt"
sed '$d' "$out/project.txt" > "$out/evidence.sha256"
sha256sum "$OCD_RAID"/data/ocd_rsi/bench-v5/*.json* "$runs/exclusions/dev_v5_14b_failed_20261207.txt" \
  "$out"/*.json "$out"/*.tex docs/paper/PatientRSI{.pdf,-source.zip} \
  docs/experiment/2026-12-14_{free_generation,grpo*}.md >> "$out/evidence.sha256"
sha256sum --quiet --check "$out/evidence.sha256"
sha256sum "$out/evidence.sha256"
echo "Verified $out"
