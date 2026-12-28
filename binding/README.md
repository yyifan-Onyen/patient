# When Should a Simulated Patient Disagree?

[Experiment index](../docs/experiment/binding/README.md) · [Study protocol](../docs/experiment/binding/protocol.md) · [Paper and figures](../docs/paper/binding/README.md)

We test whether a simulated speaker can both confirm and correct a proposed detail. Each history contains both candidate words. The principal comparison in this draft uses development data while the complete registered evaluation runs. Additional studies have separate samples and evaluation plans.

## Reproduce a check without model weights

From the repository root, activate the project environment. Run `python -m binding.aside_score test` for a numerical check using constructed inputs. No GPU or public service is required. The experiment index distinguishes the local artifacts needed for larger replays. The registered runs are defined in [freeze.py](freeze.py). Older pipelines in this repository use different evaluation metrics.
