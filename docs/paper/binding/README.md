# When Should a Simulated Patient Disagree?

[Read the shorter draft](Verification-review.pdf) · [Read the full draft](Verification.pdf) · [View the LaTeX](paper.tex) · [Research log](../../experiment/binding/README.md)

We test whether a simulated speaker can both confirm and correct a proposed detail. Each history contains both candidate words. The principal comparison in this draft uses development data while the complete registered evaluation runs. Additional studies have separate samples and evaluation plans.

This directory contains an ACL-format working paper. The shorter draft uses the same main article with a selected appendix. Neither PDF is an acceptance notice. All interviews used here are synthetic. The study makes no claim about clinical outcomes or human agreement.

## Build

With Tectonic and the standard TeX packages available, run `tectonic paper.tex` from this directory. The checked-in figure sources use the data reported in the paper. The project build runs `bash docs/paper/binding/build.sh` from the repository root using a local TeX cache. In that environment `python -m binding.review_bundle Verification` prepares and verifies the shorter version. The local model checkpoints, raw generations, and restricted analysis archives are outside Git.

The ACL style files are from the [official distribution](https://github.com/acl-org/acl-style-files). The [research checklist](../../experiment/binding/responsible.md) records source terms, resource measurements and outstanding author checks.
