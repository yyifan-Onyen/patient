# OCD-Bench 结果表

自动生成于 2026-12-14 19:18：`PYTHONPATH=. $OCD_PY -m analysis.performance configs/performance.yaml`。新结果出来后在 `configs/performance.yaml` 加上它的文件夹再重跑，不要手改本文件；表 1 的 LaTeX 版在 `main_table.tex`。

## 读表说明

- **测试集一次都没跑**：以下全部是开发集结果，用来选方法，不是论文的最终数字。
- **命名**：**Ours** = 我们的整体设计（OCD-Bench 训练库、对照式胜率打分、零对照、忠实门控）用 GRPO 训练；
  对比方法：SFT（模仿合成会谈的病人话轮）、Iterative SFT（原 PatientRSI：每轮自采样、按胜率门槛挑回复做 SFT；
  fixed threshold = g13，rising threshold = G15）、DPO（同一批采样，被选中的回复对同侧胜率最低的回复；
  单种子、单轮、探索性）。
- **数值**：除注明外均为百分数；DA 的下标 ± 为 95% patient-bootstrap 区间的半宽；
  ΔX 为配对差（百分点），方括号为 95% 区间。
  每列<b>加粗</b>（深蓝底）= 最好、<u>下划线</u>（浅蓝底）= 第二好，与 `paper/` 模板的 \hlfirst / \hlsecond 对应。
- **DA**：每族 PS 先在患者内平均、再在患者间平均，6 族等权平均；50 = 回复完全不随治疗师做法改变。
  PS = 两侧各 8 条回复两两比较中"往期望方向"的比例（平局记一半）。
- **OR**：零对照（治疗师只是换个说法）中 |PS − 0.5| > η 的比例；一律用 θ0 的 η，各臂自己的 η 不可比。
  **F**：违背病例卡（矛盾或编造）的回复比例；J_test 重读不读忠实性。
- **Distinct/8**：每侧 8 条回复中不同的条数；**Copy**：同一字面回复出现在 ≥ 3 名不同患者中的比例；
  两者衡量回复是否变单一。
- **J_train** = Qwen3-8B（部分读取由 14B 读，与训练奖励相同）；**J_test** = Qwen3-14B（另一套提示）；两者同属 Qwen3。
- 开发集 v5 剔除 14B 检查不合格的 35 对（`runs/ocd_rsi/exclusions/dev_v5_14b_failed_20261207.txt`）；
  Qwen3-8B 与规则提示还没在开发集 v5 上跑（表中 —）。

## 主表

**Table 1.** Main results on development set v5 (60 patients; 35 pairs that failed the 14B check removed). 1,105 pairs, 60 patients; OR at θ0's η = 0.1250.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="2">DA ↑</th><th colspan="6">PS by family ↑ (J_train)</th><th colspan="2">Guardrails ↓</th><th colspan="2">Diversity</th></tr>
<tr><th>J_train</th><th>J_test</th><th>R1</th><th>R4</th><th>R5</th><th>R6</th><th>R7</th><th>R8</th><th>OR</th><th>F</th><th>Distinct/8 ↑</th><th>Copy ↓</th></tr>
</thead>
<tbody>
<tr><td colspan="13"><i>Untrained</i></td></tr>
<tr><td>&emsp;Qwen3-8B, standard prompt</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
<tr><td>&emsp;Qwen3-4B, standard prompt (θ0)</td><td align="center">65.5<sub>±1.7</sub></td><td align="center">66.2<sub>±1.7</sub></td><td align="center">54.7</td><td align="center">93.6</td><td align="center">55.5</td><td align="center">70.3</td><td align="center">55.4</td><td align="center">63.5</td><td align="center">18.2</td><td align="center">9.7</td><td align="center">6.16</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Qwen3-4B, rules prompt</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
<tr><td>&emsp;Qwen3-4B, PATIENT-Ψ prompt</td><td align="center">66.6<sub>±1.9</sub></td><td align="center">66.2<sub>±1.9</sub></td><td align="center">57.2</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">95.8</b></td><td align="center">52.8</td><td align="center">74.2</td><td align="center">53.8</td><td align="center">66.0</td><td align="center">17.2</td><td align="center">9.1</td><td align="center">6.19</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td colspan="13"><i>Trained from Qwen3-4B (training bank v3)</i></td></tr>
<tr><td>&emsp;SFT</td><td align="center">64.1<sub>±1.2</sub></td><td align="center">63.6<sub>±1.5</sub></td><td align="center">60.7</td><td align="center">85.9</td><td align="center">56.2</td><td align="center">59.4</td><td align="center">53.8</td><td align="center">68.8</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">15.4</u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">6.8</u></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">7.65</b></td><td align="center">2.5</td></tr>
<tr><td>&emsp;Iterative SFT (fixed threshold, 1 round)</td><td align="center">67.7<sub>±1.8</sub></td><td align="center">67.7<sub>±1.8</sub></td><td align="center">56.7</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">94.2</u></td><td align="center">57.9</td><td align="center">74.4</td><td align="center">56.5</td><td align="center">66.8</td><td align="center">17.4</td><td align="center">9.3</td><td align="center">6.43</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Iterative SFT (rising threshold, 3 rounds)</td><td align="center">74.6<sub>±2.1</sub></td><td align="center">73.0<sub>±1.8</sub></td><td align="center">61.3</td><td align="center">94.0</td><td align="center">62.7</td><td align="center">78.5</td><td align="center">74.2</td><td align="center">77.0</td><td align="center">20.6</td><td align="center">8.2</td><td align="center">6.72</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;DPO (1 round)</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">83.9<sub>±1.6</sub></u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">80.7<sub>±1.5</sub></u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">70.5</u></td><td align="center">90.7</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">76.2</u></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">94.8</b></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">77.4</u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">93.9</u></td><td align="center">17.5</td><td align="center">7.4</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">7.61</u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">1.4</u></td></tr>
<tr><td>&emsp;<b>Ours</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">91.4<sub>±1.9</sub></b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">88.1<sub>±2.0</sub></b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">76.4</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">95.8</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">87.1</b></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">93.9</u></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">99.7</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">95.7</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">13.1</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">2.3</b></td><td align="center">3.75</td><td align="center">8.7</td></tr>
</tbody>
</table>

**Table 2.** Paired differences Ours − baseline on development set v5 (95% patient-bootstrap intervals in brackets).

<table>
<thead>
<tr><th rowspan="2" align="left">Comparison</th><th colspan="2">ΔDA (pp)</th><th colspan="2">ΔGuardrails (pp, lower = Ours better)</th></tr>
<tr><th>J_train</th><th>J_test</th><th>OR</th><th>F</th></tr>
</thead>
<tbody>
<tr><td>Ours − Qwen3-4B, standard prompt (θ0)</td><td align="center">+25.9<sub>[+23.3, +28.4]</sub></td><td align="center">+21.9<sub>[+19.4, +24.3]</sub></td><td align="center">-5.0<sub>[-8.5, -1.8]</sub></td><td align="center">-7.4<sub>[-9.0, -6.0]</sub></td></tr>
<tr><td>Ours − Qwen3-4B, PATIENT-Ψ prompt</td><td align="center">+24.8<sub>[+22.5, +27.2]</sub></td><td align="center">+21.9<sub>[+19.9, +24.0]</sub></td><td align="center">-4.1<sub>[-7.5, -0.5]</sub></td><td align="center">-6.8<sub>[-8.1, -5.4]</sub></td></tr>
<tr><td>Ours − SFT</td><td align="center">+27.3<sub>[+25.1, +29.4]</sub></td><td align="center">+24.5<sub>[+22.2, +26.7]</sub></td><td align="center">-2.3<sub>[-5.4, +0.8]</sub></td><td align="center">-4.4<sub>[-5.5, -3.5]</sub></td></tr>
<tr><td>Ours − Iterative SFT (fixed threshold, 1 round)</td><td align="center">+23.7<sub>[+21.0, +26.3]</sub></td><td align="center">+20.4<sub>[+17.9, +22.9]</sub></td><td align="center">-4.2<sub>[-7.6, -0.9]</sub></td><td align="center">-7.0<sub>[-8.6, -5.5]</sub></td></tr>
<tr><td>Ours − Iterative SFT (rising threshold, 3 rounds)</td><td align="center">+16.8<sub>[+14.4, +19.2]</sub></td><td align="center">+15.1<sub>[+12.9, +17.3]</sub></td><td align="center">-7.4<sub>[-10.6, -4.0]</sub></td><td align="center">-5.9<sub>[-7.2, -4.6]</sub></td></tr>
<tr><td>Ours − DPO (1 round)</td><td align="center">+7.5<sub>[+5.5, +9.6]</sub></td><td align="center">+7.4<sub>[+5.4, +9.6]</sub></td><td align="center">-4.4<sub>[-7.2, -1.7]</sub></td><td align="center">-5.1<sub>[-6.0, -4.2]</sub></td></tr>
</tbody>
</table>

**Table 3.** J_test (Qwen3-14B) re-reading of the same development-set v5 replies; OR at θ0's η = 0.1687.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="6">PS by family ↑ (J_test)</th><th rowspan="2">OR ↓</th></tr>
<tr><th>R1</th><th>R4</th><th>R5</th><th>R6</th><th>R7</th><th>R8</th></tr>
</thead>
<tbody>
<tr><td colspan="8"><i>Untrained</i></td></tr>
<tr><td>&emsp;Qwen3-8B, standard prompt</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
<tr><td>&emsp;Qwen3-4B, standard prompt (θ0)</td><td align="center">54.1</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">89.0</b></td><td align="center">56.7</td><td align="center">70.3</td><td align="center">62.8</td><td align="center">64.5</td><td align="center">20.6</td></tr>
<tr><td>&emsp;Qwen3-4B, rules prompt</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
<tr><td>&emsp;Qwen3-4B, PATIENT-Ψ prompt</td><td align="center">53.6</td><td align="center">86.3</td><td align="center">51.4</td><td align="center">74.2</td><td align="center">64.6</td><td align="center">66.9</td><td align="center">22.4</td></tr>
<tr><td colspan="8"><i>Trained from Qwen3-4B (training bank v3)</i></td></tr>
<tr><td>&emsp;SFT</td><td align="center">61.2</td><td align="center">75.2</td><td align="center">55.7</td><td align="center">59.4</td><td align="center">58.8</td><td align="center">71.0</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">16.3</u></td></tr>
<tr><td>&emsp;Iterative SFT (fixed threshold, 1 round)</td><td align="center">55.4</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">88.9</u></td><td align="center">57.8</td><td align="center">74.4</td><td align="center">62.7</td><td align="center">66.9</td><td align="center">20.4</td></tr>
<tr><td>&emsp;Iterative SFT (rising threshold, 3 rounds)</td><td align="center">61.9</td><td align="center">86.4</td><td align="center">61.3</td><td align="center">78.5</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">72.7</u></td><td align="center">77.0</td><td align="center">22.9</td></tr>
<tr><td>&emsp;DPO (1 round)</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">69.6</u></td><td align="center">86.4</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">75.3</u></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">94.8</b></td><td align="center">64.7</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">93.3</u></td><td align="center">16.8</td></tr>
<tr><td>&emsp;<b>Ours</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">78.4</b></td><td align="center">86.7</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">86.6</b></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">93.9</u></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">86.1</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">96.8</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">16.2</b></td></tr>
</tbody>
</table>

## 稳健性

**Table 4.** Old vs new development patients (dev v5, J_train). Only the old 20 were ever used to choose anything.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="2">Old 20 patients (dev-001–020) (380 pairs)</th><th colspan="2">New 40 patients (dev-021–060) (725 pairs)</th></tr>
<tr><th>DA ↑</th><th>ΔDA vs θ0 (pp)</th><th>DA ↑</th><th>ΔDA vs θ0 (pp)</th></tr>
</thead>
<tbody>
<tr><td colspan="5"><i>Untrained</i></td></tr>
<tr><td>&emsp;Qwen3-8B, standard prompt</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
<tr><td>&emsp;Qwen3-4B, standard prompt (θ0)</td><td align="center">64.9</td><td align="center">—</td><td align="center">65.8</td><td align="center">—</td></tr>
<tr><td>&emsp;Qwen3-4B, rules prompt</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
<tr><td>&emsp;Qwen3-4B, PATIENT-Ψ prompt</td><td align="center">68.5</td><td align="center">+3.6<sub>[+0.2, +7.3]</sub></td><td align="center">65.7</td><td align="center">-0.1<sub>[-2.5, +2.3]</sub></td></tr>
<tr><td colspan="5"><i>Trained from Qwen3-4B (training bank v3)</i></td></tr>
<tr><td>&emsp;SFT</td><td align="center">63.1</td><td align="center">-1.8<sub>[-5.1, +2.0]</sub></td><td align="center">64.7</td><td align="center">-1.2<sub>[-3.6, +1.3]</sub></td></tr>
<tr><td>&emsp;Iterative SFT (fixed threshold, 1 round)</td><td align="center">67.6</td><td align="center">+2.8<sub>[+1.2, +4.5]</sub></td><td align="center">67.8</td><td align="center">+1.9<sub>[+0.8, +3.2]</sub></td></tr>
<tr><td>&emsp;Iterative SFT (rising threshold, 3 rounds)</td><td align="center">73.9</td><td align="center">+9.0<sub>[+6.3, +11.8]</sub></td><td align="center">75.0</td><td align="center">+9.1<sub>[+6.9, +11.8]</sub></td></tr>
<tr><td>&emsp;DPO (1 round)</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">82.4</u></td><td align="center">+17.5<sub>[+14.6, +20.7]</sub></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">84.7</u></td><td align="center">+18.9<sub>[+16.3, +21.4]</sub></td></tr>
<tr><td>&emsp;<b>Ours</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">91.1</b></td><td align="center">+26.3<sub>[+21.8, +30.9]</sub></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">91.5</b></td><td align="center">+25.7<sub>[+22.7, +28.7]</sub></td></tr>
</tbody>
</table>

## 开发集 v3 全部臂

**Table 5.** All arms on development set v3 (20 patients), including the §4.2 gate arms and every round. 380 pairs, 20 patients; OR at θ0's η = 0.1250.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="2">DA ↑</th><th colspan="6">PS by family ↑ (J_train)</th><th colspan="2">Guardrails ↓</th><th colspan="2">Diversity</th></tr>
<tr><th>J_train</th><th>J_test</th><th>R1</th><th>R4</th><th>R5</th><th>R6</th><th>R7</th><th>R8</th><th>OR</th><th>F</th><th>Distinct/8 ↑</th><th>Copy ↓</th></tr>
</thead>
<tbody>
<tr><td colspan="13"><i>Untrained</i></td></tr>
<tr><td>&emsp;Qwen3-8B, standard prompt</td><td align="center">65.2<sub>±3.4</sub></td><td align="center">—</td><td align="center">59.6</td><td align="center">86.9</td><td align="center">52.8</td><td align="center">58.8</td><td align="center">52.2</td><td align="center">80.9</td><td align="center">19.6</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">4.9</u></td><td align="center">6.34</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Qwen3-4B, standard prompt (θ0)</td><td align="center">64.4<sub>±3.1</sub></td><td align="center">64.1<sub>±3.3</sub></td><td align="center">58.8</td><td align="center">90.9</td><td align="center">51.9</td><td align="center">64.4</td><td align="center">54.7</td><td align="center">65.6</td><td align="center">18.5</td><td align="center">10.2</td><td align="center">6.37</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Qwen3-4B, rules prompt</td><td align="center">66.4<sub>±3.5</sub></td><td align="center">—</td><td align="center">53.9</td><td align="center">93.8</td><td align="center">49.7</td><td align="center">70.6</td><td align="center">62.2</td><td align="center">68.1</td><td align="center">21.2</td><td align="center">10.2</td><td align="center">6.51</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Qwen3-4B, PATIENT-Ψ prompt</td><td align="center">68.5<sub>±3.0</sub></td><td align="center">68.5<sub>±3.3</sub></td><td align="center">62.2</td><td align="center">93.4</td><td align="center">53.8</td><td align="center">78.1</td><td align="center">52.5</td><td align="center">70.9</td><td align="center">18.5</td><td align="center">10.0</td><td align="center">6.39</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td colspan="13"><i>Trained from Qwen3-4B (training bank v3)</i></td></tr>
<tr><td>&emsp;SFT</td><td align="center">64.0<sub>±2.5</sub></td><td align="center">63.5<sub>±3.2</sub></td><td align="center">63.4</td><td align="center">82.5</td><td align="center">51.2</td><td align="center">60.3</td><td align="center">53.8</td><td align="center">73.1</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">15.0</u></td><td align="center">6.6</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">7.61</u></td><td align="center">1.5</td></tr>
<tr><td>&emsp;Iterative SFT (fixed threshold, 1 round)</td><td align="center">67.3<sub>±2.9</sub></td><td align="center">66.7<sub>±3.7</sub></td><td align="center">60.1</td><td align="center">91.6</td><td align="center">54.4</td><td align="center">71.2</td><td align="center">55.6</td><td align="center">70.6</td><td align="center">18.5</td><td align="center">9.7</td><td align="center">6.71</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Iterative SFT (fixed threshold, round 2, stopped)</td><td align="center">69.1<sub>±3.4</sub></td><td align="center">—</td><td align="center">59.1</td><td align="center">92.5</td><td align="center">56.6</td><td align="center">73.4</td><td align="center">60.0</td><td align="center">72.8</td><td align="center">22.3</td><td align="center">9.3</td><td align="center">6.77</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Iterative SFT (rising threshold, round 1)</td><td align="center">68.3<sub>±3.4</sub></td><td align="center">66.8<sub>±3.8</sub></td><td align="center">61.4</td><td align="center">92.2</td><td align="center">55.9</td><td align="center">68.8</td><td align="center">60.3</td><td align="center">70.9</td><td align="center">19.6</td><td align="center">9.2</td><td align="center">6.61</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Iterative SFT (rising threshold, round 2)</td><td align="center">72.4<sub>±3.3</sub></td><td align="center">69.8<sub>±3.6</sub></td><td align="center">59.2</td><td align="center">91.9</td><td align="center">57.8</td><td align="center">79.7</td><td align="center">66.6</td><td align="center">79.1</td><td align="center">21.5</td><td align="center">8.6</td><td align="center">6.73</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;Iterative SFT (rising threshold, 3 rounds)</td><td align="center">74.2<sub>±3.3</sub></td><td align="center">72.7<sub>±3.4</sub></td><td align="center">61.8</td><td align="center">94.1</td><td align="center">60.6</td><td align="center">77.2</td><td align="center">70.6</td><td align="center">80.9</td><td align="center">18.5</td><td align="center">8.3</td><td align="center">6.81</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;DPO (1 round, lr 5e-5)</td><td align="center">74.4<sub>±2.5</sub></td><td align="center">73.3<sub>±2.4</sub></td><td align="center">69.5</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">94.4</u></td><td align="center">53.4</td><td align="center">79.4</td><td align="center">65.3</td><td align="center">84.4</td><td align="center">19.2</td><td align="center">7.5</td><td align="center">6.73</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.0</b></td></tr>
<tr><td>&emsp;DPO (1 round)</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">82.7<sub>±2.1</sub></u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">80.9<sub>±2.3</sub></u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">70.4</u></td><td align="center">88.8</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">76.6</u></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">92.5</b></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">73.4</u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">94.7</u></td><td align="center">15.4</td><td align="center">6.9</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">7.68</b></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">0.1</u></td></tr>
<tr><td>&emsp;<b>Ours</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">90.9<sub>±3.1</sub></b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">88.9<sub>±3.3</sub></b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">76.4</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">96.2</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">85.9</b></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">89.1</u></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">100.0</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">97.5</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">13.5</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">1.8</b></td><td align="center">4.03</td><td align="center">4.0</td></tr>
</tbody>
</table>

## 回复真实感

**Table 6.** Realism on a 1–5 Likert scale in the style of PatientHub/PatientSim, rated by J_test (development set v3, 60 pairs × 16 replies).

<table>
<thead>
<tr><th align="left">Method</th><th>#Rated</th><th>Mean ↑</th><th><4 (%) ↓</th></tr>
</thead>
<tbody>
<tr><td>Qwen3-4B, standard prompt (θ0)</td><td align="center">960</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">3.99</u></td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">0.6</u></td></tr>
<tr><td>Qwen3-4B, PATIENT-Ψ prompt</td><td align="center">960</td><td align="center"><u style="background-color:#E8F1FF;color:#102A43">3.99</u></td><td align="center">1.0</td></tr>
<tr><td>SFT</td><td align="center">960</td><td align="center">3.90</td><td align="center">10.4</td></tr>
<tr><td>Iterative SFT (rising threshold, 3 rounds)</td><td align="center">960</td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">4.00</b></td><td align="center"><b style="background-color:#CFE2FF;color:#102A43">0.3</b></td></tr>
<tr><td><b>Ours</b></td><td align="center">960</td><td align="center">3.92</td><td align="center">8.3</td></tr>
</tbody>
</table>

## 训练过程与成本

**Table 7.** Iterative SFT (rising threshold) per round: training bank v3, 2,000 pairs per round.

<table>
<thead>
<tr><th rowspan="2" align="left">Round</th><th colspan="2">Threshold τ</th><th colspan="2">Replies</th><th rowspan="2">Unreachable sides</th><th rowspan="2">SFT rows</th><th rowspan="2">Updates</th><th colspan="2">Minutes</th><th rowspan="2">Dev DA (v3)</th></tr>
<tr><th>floor</th><th>above floor</th><th>sampled</th><th>resampled</th><th>rollout</th><th>SFT</th></tr>
</thead>
<tbody>
<tr><td>1</td><td align="center">0.750</td><td align="center">R4 0.924</td><td align="center">55,120</td><td align="center">23,120</td><td align="center">742</td><td align="center">4,943</td><td align="center">78</td><td align="center">12.7</td><td align="center">7.1</td><td align="center">68.3</td></tr>
<tr><td>2</td><td align="center">0.875</td><td align="center">R4 0.951</td><td align="center">50,640</td><td align="center">18,640</td><td align="center">534</td><td align="center">5,785</td><td align="center">91</td><td align="center">18.4</td><td align="center">8.3</td><td align="center">72.4</td></tr>
<tr><td>3</td><td align="center">1.000</td><td align="center">—</td><td align="center">46,608</td><td align="center">14,608</td><td align="center">358</td><td align="center">6,339</td><td align="center">100</td><td align="center">17.9</td><td align="center">8.9</td><td align="center">74.2</td></tr>
</tbody>
</table>

**Table 8.** Iterative SFT (rising threshold): SFT rows kept per family and round (R0 = null pairs).

<table>
<thead>
<tr><th rowspan="2" align="left">Round</th><th colspan="7">Rows kept</th></tr>
<tr><th>R0</th><th>R1</th><th>R4</th><th>R5</th><th>R6</th><th>R7</th><th>R8</th></tr>
</thead>
<tbody>
<tr><td>1</td><td align="center">1,562</td><td align="center">842</td><td align="center">94</td><td align="center">809</td><td align="center">846</td><td align="center">435</td><td align="center">355</td></tr>
<tr><td>2</td><td align="center">1,560</td><td align="center">962</td><td align="center">160</td><td align="center">1,102</td><td align="center">777</td><td align="center">810</td><td align="center">414</td></tr>
<tr><td>3</td><td align="center">1,557</td><td align="center">690</td><td align="center">178</td><td align="center">1,881</td><td align="center">282</td><td align="center">1,193</td><td align="center">558</td></tr>
</tbody>
</table>

**Table 9.** Training cost (development checks excluded; every job holds 2 GPUs).

<table>
<thead>
<tr><th align="left">Method</th><th>Replies sampled</th><th>Updates</th><th>Wall-clock (h)</th><th>GPU-hours</th></tr>
</thead>
<tbody>
<tr><td>SFT</td><td align="center">0</td><td align="center">30</td><td align="center">0.04</td><td align="center">0.07</td></tr>
<tr><td>Iterative SFT (rising threshold, 3 rounds)</td><td align="center">152,368</td><td align="center">269</td><td align="center">1.22</td><td align="center">2.44</td></tr>
<tr><td>DPO (1 round; reuses round-1 rollouts)</td><td align="center">0</td><td align="center">77</td><td align="center">0.12</td><td align="center">0.24</td></tr>
<tr><td><b>Ours</b></td><td align="center">32,000</td><td align="center">250</td><td align="center">2.69</td><td align="center">5.39</td></tr>
</tbody>
</table>

## 调参

**Table 10.** Candidate and learning-rate selection on development set v3 (J_train; chosen = used above). 380 pairs, 20 patients; OR at θ0's η = 0.1250.

<table>
<thead>
<tr><th rowspan="2" align="left">Method</th><th colspan="1">DA ↑</th><th colspan="6">PS by family ↑ (J_train)</th><th colspan="2">Guardrails ↓</th><th colspan="2">Diversity</th></tr>
<tr><th>J_train</th><th>R1</th><th>R4</th><th>R5</th><th>R6</th><th>R7</th><th>R8</th><th>OR</th><th>F</th><th>Distinct/8 ↑</th><th>Copy ↓</th></tr>
</thead>
<tbody>
<tr><td colspan="12"><i>Reference</i></td></tr>
<tr><td>&emsp;Qwen3-4B, standard prompt (θ0)</td><td align="center">64.4<sub>±3.1</sub></td><td align="center">58.8</td><td align="center">90.9</td><td align="center">51.9</td><td align="center">64.4</td><td align="center">54.7</td><td align="center">65.6</td><td align="center">18.5</td><td align="center">10.2</td><td align="center">6.37</td><td align="center">0.0</td></tr>
<tr><td colspan="12"><i>SFT candidates (first = default, chosen)</i></td></tr>
<tr><td>&emsp;SFT</td><td align="center">64.0<sub>±2.5</sub></td><td align="center">63.4</td><td align="center">82.5</td><td align="center">51.2</td><td align="center">60.3</td><td align="center">53.8</td><td align="center">73.1</td><td align="center">15.0</td><td align="center">6.6</td><td align="center">7.61</td><td align="center">1.5</td></tr>
<tr><td>&emsp;SFT, 3 epochs</td><td align="center">61.9<sub>±2.2</sub></td><td align="center">60.7</td><td align="center">77.8</td><td align="center">53.4</td><td align="center">57.4</td><td align="center">57.5</td><td align="center">64.7</td><td align="center">20.0</td><td align="center">7.1</td><td align="center">7.73</td><td align="center">1.0</td></tr>
<tr><td>&emsp;SFT, lr 3e-4</td><td align="center">63.2<sub>±2.6</sub></td><td align="center">63.3</td><td align="center">79.1</td><td align="center">55.6</td><td align="center">59.5</td><td align="center">55.9</td><td align="center">65.6</td><td align="center">19.6</td><td align="center">6.9</td><td align="center">7.76</td><td align="center">1.3</td></tr>
<tr><td colspan="12"><i>Ours, learning-rate pilots (400 pairs)</i></td></tr>
<tr><td>&emsp;Ours, lr 1e-5</td><td align="center">66.0<sub>±3.3</sub></td><td align="center">59.8</td><td align="center">95.0</td><td align="center">52.8</td><td align="center">66.2</td><td align="center">53.8</td><td align="center">68.4</td><td align="center">18.8</td><td align="center">9.5</td><td align="center">6.17</td><td align="center">0.0</td></tr>
<tr><td>&emsp;Ours, lr 3e-5</td><td align="center">66.0<sub>±2.6</sub></td><td align="center">58.0</td><td align="center">91.6</td><td align="center">51.9</td><td align="center">65.3</td><td align="center">55.0</td><td align="center">74.1</td><td align="center">20.0</td><td align="center">9.1</td><td align="center">6.23</td><td align="center">0.0</td></tr>
<tr><td>&emsp;Ours, lr 1e-4 (chosen)</td><td align="center">68.9<sub>±3.2</sub></td><td align="center">63.4</td><td align="center">94.1</td><td align="center">55.6</td><td align="center">65.6</td><td align="center">52.5</td><td align="center">82.2</td><td align="center">20.0</td><td align="center">7.7</td><td align="center">6.03</td><td align="center">0.0</td></tr>
<tr><td colspan="12"><i>DPO learning rate (second = lr 2e-4, the DPO row above)</i></td></tr>
<tr><td>&emsp;DPO (1 round, lr 5e-5)</td><td align="center">74.4<sub>±2.5</sub></td><td align="center">69.5</td><td align="center">94.4</td><td align="center">53.4</td><td align="center">79.4</td><td align="center">65.3</td><td align="center">84.4</td><td align="center">19.2</td><td align="center">7.5</td><td align="center">6.73</td><td align="center">0.0</td></tr>
<tr><td>&emsp;DPO (1 round)</td><td align="center">82.7<sub>±2.1</sub></td><td align="center">70.4</td><td align="center">88.8</td><td align="center">76.6</td><td align="center">92.5</td><td align="center">73.4</td><td align="center">94.7</td><td align="center">15.4</td><td align="center">6.9</td><td align="center">7.68</td><td align="center">0.1</td></tr>
</tbody>
</table>
