## Table 1: Tier B Main Comparison (E2)

| Method | $W_{\rm lo}$ (mean±sd) | $W_{\rm hi}$ (mean) | Cert. Sep. | $\Delta_{\rm under}$ | Idle Overhead | 6-Script Mean | Braking Prob | Prop. Ratio | False Sw. | CD Rej. | Fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Certified_FSP** | 24.70 ± 1.18 | 29.96 | — | -23.25 (cert) | -0.01 | 13.32 | 99.5% | 0.76 | 0.29 | 0.13 | 2.0% |
| **B0_Passive** | 31.63 ± 0.01 | 35.81 | 100% | — | +0.00 | 18.15 | 100.0% | 0.98 | 0.00 | 0.00 | 0.0% |
| **B1_AFS** | 27.05 ± 0.06 | 30.03 | 0% | — | -0.01 | 12.59 | 99.8% | 0.78 | 0.09 | 0.00 | 0.0% |
| **B2_PLG** | 31.61 ± 0.02 | 35.58 | 100% | — | -0.00 | 18.01 | 100.0% | 0.98 | 0.02 | 0.00 | 0.0% |
| **B3_IUI** | 23.37 ± 0.01 | 26.48 | 0% | — | +0.00 | 11.59 | 100.0% | 2.02 | 0.00 | 0.00 | 0.0% |
| **B3_Rand** | 25.11 ± 0.06 | 28.51 | 0% | — | -0.00 | 12.87 | 100.0% | 0.82 | 0.02 | 0.00 | 0.0% |
| **B4a_NomRL** | 30.20 ± 0.89 | 33.66 | 67% | +9.31 | -0.00 | 13.19 | 99.8% | 0.90 | 0.09 | 0.07 | 19.2% |
| **B4b_DR_RL** | 30.99 ± 0.40 | 33.64 | 100% | +19.82 | -0.01 | 11.18 | 100.0% | 0.94 | 0.03 | 0.00 | 1.1% |
| **B5_VanFSP** | 30.66 ± 0.08 | 34.90 | 100% | +10.35 | -0.00 | 17.04 | 100.0% | 0.96 | 0.03 | 0.02 | 0.1% |
| **B6_OSMCCFR** | 28.90 ± 0.08 | 32.54 | 0% | +12.90 | -0.00 | 14.44 | 99.7% | 0.84 | 0.73 | 0.08 | 0.3% |

## Table 2: Mechanism Attribution (E3) & Algorithm Ablations (E4)

### E3: Mechanism Attribution & Fixed-Attack Negative Control

| Variant | CFSP $W_{\rm lo}$ | B3 $W_{\rm lo}$ | Adv vs B3 | B4a $W_{\rm lo}$ | Adv vs B4a | Fixed S1 (CFSP vs B4a) |
|---|---:|---:|---:|---:|---:|---:|
| Full_Baseline | 24.59 | 22.48 | -2.10 | 30.36 | +5.77 | 23.90 vs 20.87 (PoR=+3.03) |
| Off_M1_Persistence | 25.29 | 22.48 | -2.80 | 30.36 | +5.08 | 24.15 vs 20.87 (PoR=+3.28) |
| Off_M2_Cooldown | 24.29 | 22.48 | -1.81 | 30.18 | +5.88 | 23.89 vs 20.89 (PoR=+3.00) |
| Off_M2b_BetaFeedback | 27.70 | 20.77 | -6.94 | 28.79 | +1.09 | 26.05 vs 20.87 (PoR=+5.18) |
| Off_M3_TightMargin | 0.07 | 0.00 | -0.07 | 0.10 | +0.03 | 0.00 vs 0.00 (PoR=+0.00) |
| Off_M4_BenignOutage | 26.53 | 23.75 | -2.78 | 31.64 | +5.11 | 24.19 vs 20.28 (PoR=+3.91) |
| Off_M5_ResourceCap | 24.59 | 22.48 | -2.10 | 30.36 | +5.77 | 23.90 vs 20.87 (PoR=+3.03) |

### E4: Algorithm 1 Component Ablations (A1–A4)

| Variant | $W_{\rm lo}$ (mean±sd) | $W_{\rm hi}$ | Train $B_{\rm out}/J_{\max}$ | Fallback | Stored $|\mathcal{H}_D|$ |
|---|---:|---:|---:|---:|---:|
| Full_Alg1 | 25.11 ± 1.32 | 36.69 | 0.2500 | 3.4% | 10349 |
| A1_GlobalBound | 25.06 ± 0.17 | 36.71 | 0.2500 | 2.8% | 10506 |
| A2_DefaultSupport | 25.06 ± 0.17 | 36.71 | 0.2500 | 2.8% | 10506 |
| A3_BiasedAveraging | 24.65 ± 0.93 | 36.62 | 0.2500 | 1.9% | 8438 |
| A4a_LastRound | 24.91 ± 1.11 | 36.64 | 0.2500 | 3.3% | 10643 |
| A4b_NoRoundCap | 27.38 ± 0.79 | 38.17 | 0.2187 | 9.1% | 3242 |
| OrigRange_0_1 | 25.06 ± 0.17 | 36.71 | 1.0000 | 2.8% | 10506 |

### E4-Cert: Same-Policy Certificate Tightness on Tier B (1.2M Attacker ORLC)

| Certificate Variant | $\overline{v}_A$ | $W_{\rm hi}$ (task·s) | Attacker Tree Nodes |
|---|---:|---:|---:|
| Full_Alg1_LocalTight | 0.9264 | 31.38 | 14580 |
| A1_GlobalBound_Sk | 1.0000 | 47.95 | 14850 |
| A2_DefaultSupport_Dk | 1.0000 | 47.95 | 14850 |
| OrigRange_0_1 | 1.0000 | 47.95 | 14851 |

### E4-TierA: Two-Sided Certificate & Exact Gap Ablations (Tier A, 100k eps)

| Variant | $B_{\rm out}/J_{\max}$ | Exact $W_q$ | Exact Gap | Rounds |
|---|---:|---:|---:|---:|
| Full_Alg1 | 0.1883 | 0.9223 | 0.0220 | 7 |
| A1_GlobalBound | 0.2500 | 0.9241 | 0.0238 | 7 |
| A2_DefaultSupport | 0.2235 | 0.9270 | 0.0267 | 7 |
| A3_BiasedAveraging | 0.1870 | 0.9206 | 0.0203 | 7 |
| A4a_LastRound | 0.1883 | 0.9193 | 0.0190 | 7 |
| A4b_NoRoundCap | 0.1756 | 0.9336 | 0.0333 | 2 |
