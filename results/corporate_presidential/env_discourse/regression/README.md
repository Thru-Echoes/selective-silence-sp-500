# Case 3: company fixed-effects regression of the passage codes

**EXPLORATORY, not citable** until the second-coder check (`run_v2.json` has `citable: false`).

**The question:** within the same company, how do the shares of environmental language features
change across presidential terms, and does the change differ between earnings calls and reports?

## Files

- `plan_v2.json`: the plan as estimated (`env-discourse-fe-v2`). It is registered by Oliver's
  instruction to run it, pins the SHA-256 of the merged v1.2 codes (`codes_v12.csv`), and sets
  every model, contrast and rule in advance. `plan_v1.json` is the earlier draft.
- `run_v2.json`: every fit, validated as a `RegressionRun`. It holds the sample accounting,
  coefficients with company-clustered standard errors, the contrasts with bootstrap intervals
  and Holm p, the code commit and library versions.
- **Scripts:**
  - schema: `scripts/env_discourse_regression.py`;
  - estimator: `scripts/run_env_discourse_regression.py`;
  - tables below: `scripts/get_env_discourse_regression_report.py`.

## The model

**Rows:** one row per coded passage in the term-table strata. Strata drawn because of their map
placement are left out.

**Outcomes:** nine 0/1 outcomes:
- the ESG or sustainability label;
- climate or carbon words;
- explicit climate words;
- the environment central;
- a passing or boilerplate mention;
- a policy reference;
- any anchor;
- promotional tone;
- a claim cue.

**Primary model:**
- **Form:** a linear probability model on indicators for each term-by-venue cell (reference:
  Biden, reports), with company effects and stratum effects. The stratum is also the first-pass
  coding batch and the sampling design.
- **Identification:** companies seen in only one cell carry no within-company information and
  are dropped.

**Contrasts:**
- **Term change on calls:** the mean change over prepared remarks, answers and questions.
- **Calls minus reports:** the change on calls minus the change in reports.
- **Uncertainty:** 2000 company-bootstrap replicates (whole companies, each copy its own
  company), percentile intervals, two-sided p, and Holm adjustment across the nine outcomes
  within each contrast and model.

**Sensitivity models:**
- weights that give each company-term-venue cell a total of 1;
- separate company effects for calls and for reports (company by venue);
- dropping the census strata;
- a term-by-sector-group interaction (utilities and energy against the rest);
- a conditional logit grouped by company, on the log-odds scale, with 500 replicates.

## Reading (from the tables below)

Biden to Trump II on calls, comparing each company only with itself:

1. **Climate or carbon words fall: robust.**
   - The linear models give −0.142 (primary), −0.149 (cell weights), −0.191 (company by venue),
     −0.189 (without census) and −0.128 (sector split).
   - All five are significant after Holm adjustment (p from below 0.001 to 0.028).
   - The conditional logit agrees in direction. Its size, −3.338 on the log-odds scale, is
     inflated by cells where nearly all passages share one value, so read it for sign only.
   - In analysts' questions alone the drop is −0.211 (adjusted p 0.027).
2. **The ESG or sustainability label falls: direction robust, significance model-dependent.**
   - Every model gives a decline (−0.054 to −0.150).
   - It is significant after Holm adjustment with cell weights (p 0.016), without the census
     strata (p 0.04) and in the conditional logit. It is not significant in the primary model
     (p 0.088) or with company effects split by venue.
3. **Calls lose the label against reports: robust in most models.**
   - Calls minus reports: −0.207 primary (p 0.027), −0.241 with cell weights (p 0.027), −0.245
     without census (p 0.027), and −1.284 log-odds in the logit (p < 0.001).
   - Smaller and not significant with company effects split by venue (−0.154) and in the sector
     split (−0.153).
4. **Centrality falls in prepared remarks, not across calls as a whole.**
   - **Prepared remarks:** central falls by 0.157 to 0.193 in every linear model, all significant
     (p 0.048 or less; p < 0.001 in the primary model). The conditional logit agrees (p < 0.001).
   - **All calls pooled:** the change (−0.099 primary) is not significant in any model. Passing
     mentions rise (+0.129 primary) but not significantly after adjustment.
   - This corrects the reading that the within-company sign test suggested for calls as a whole.
5. **Nothing changes significantly from Trump I to Trump II on calls,** in any linear model.
6. **Sectors.**
   - **Outside utilities and energy:** the label (−0.123, adjusted p 0.048) and climate words
     (−0.153, p 0.036) fall significantly.
   - **Inside utilities and energy:** neither falls significantly.
   - **The difference between the two groups is not significant,** so no sector interaction is
     shown.
7. **Reports:** no significant change from Biden to Trump II on any outcome.

**Sample.** The primary model keeps 2,118 passages from 209 companies; 99 passages from companies
seen in only one cell drop out. Company effects split by venue keep 1,861 passages from 181
companies.

## Results

Each cell gives the estimate, the 95% bootstrap interval and the Holm-adjusted p. Generated from
`run_v2.json`; do not edit by hand.

<!-- tables -->

### primary (probability scale)

Company and coding-batch fixed effects; term, venue and term-by-venue indicators. Passages used 2118, companies 209, dropped as single-cell companies 99.

| outcome | calls biden to trump 2 | calls trump 1 to trump 2 | calls obama to trump 1 | calls trump 1 to biden | reports biden to trump 2 | calls minus reports biden to trump 2 | calls prepared biden to trump 2 | calls answers biden to trump 2 | calls questions biden to trump 2 |
|---|---|---|---|---|---|---|---|---|---|
| label | -0.092 [-0.171, -0.022] p 0.088 | -0.029 [-0.118, +0.052] p 1 | +0.086 [+0.036, +0.141] p <0.001 | +0.062 [-0.018, +0.149] p 0.966 | +0.115 [-0.011, +0.238] p 0.729 | -0.207 [-0.361, -0.057] p 0.027 | -0.109 [-0.197, -0.018] p 0.126 | -0.101 [-0.169, -0.028] p 0.072 | -0.065 [-0.224, +0.059] p 1 |
| climate_or_carbon | -0.142 [-0.213, -0.063] p 0.009 | -0.035 [-0.117, +0.054] p 1 | +0.063 [-0.002, +0.130] p 0.301 | +0.107 [+0.012, +0.210] p 0.27 | +0.013 [-0.110, +0.150] p 1 | -0.155 [-0.308, -0.005] p 0.328 | -0.107 [-0.184, -0.019] p 0.126 | -0.107 [-0.204, +0.007] p 0.462 | -0.211 [-0.340, -0.068] p 0.027 |
| explicit_climate | -0.041 [-0.088, -0.004] p 0.182 | -0.018 [-0.053, +0.026] p 1 | +0.025 [-0.006, +0.060] p 0.464 | +0.023 [-0.028, +0.085] p 1 | -0.033 [-0.125, +0.059] p 1 | -0.008 [-0.113, +0.091] p 1 | -0.030 [-0.070, +0.007] p 0.492 | -0.039 [-0.081, -0.005] p 0.216 | -0.053 [-0.130, +0.007] p 0.7 |
| central | -0.099 [-0.210, +0.024] p 0.354 | -0.103 [-0.209, +0.019] p 0.776 | +0.166 [+0.059, +0.275] p 0.032 | -0.004 [-0.104, +0.099] p 1 | +0.054 [-0.068, +0.177] p 1 | -0.153 [-0.320, +0.012] p 0.438 | -0.193 [-0.282, -0.102] p <0.001 | -0.113 [-0.257, +0.032] p 0.735 | +0.010 [-0.191, +0.242] p 1 |
| passing_or_boilerplate | +0.129 [+0.017, +0.242] p 0.182 | +0.103 [-0.033, +0.235] p 0.896 | -0.121 [-0.228, -0.006] p 0.301 | -0.026 [-0.147, +0.099] p 1 | -0.043 [-0.157, +0.073] p 1 | +0.173 [+0.010, +0.335] p 0.328 | +0.139 [+0.032, +0.243] p 0.064 | +0.118 [-0.011, +0.251] p 0.462 | +0.131 [-0.107, +0.340] p 1 |
| policy_reference | +0.085 [+0.001, +0.182] p 0.24 | -0.034 [-0.165, +0.089] p 1 | +0.038 [-0.088, +0.157] p 1 | -0.119 [-0.244, -0.005] p 0.28 | +0.050 [-0.051, +0.154] p 1 | +0.036 [-0.101, +0.178] p 1 | +0.015 [-0.069, +0.097] p 1 | +0.001 [-0.099, +0.104] p 0.969 | +0.240 [+0.054, +0.457] p 0.088 |
| any_anchor | -0.017 [-0.050, +0.015] p 0.622 | -0.024 [-0.058, +0.009] p 0.912 | +0.010 [-0.022, +0.041] p 1 | -0.007 [-0.048, +0.034] p 1 | -0.014 [-0.146, +0.123] p 1 | -0.003 [-0.147, +0.130] p 1 | -0.021 [-0.069, +0.027] p 1 | -0.015 [-0.048, +0.014] p 0.904 | -0.014 [-0.074, +0.038] p 1 |
| promotional | -0.072 [-0.148, +0.008] p 0.296 | -0.010 [-0.113, +0.102] p 1 | +0.088 [+0.002, +0.179] p 0.301 | +0.061 [-0.037, +0.161] p 1 | -0.104 [-0.221, +0.018] p 0.736 | +0.033 [-0.122, +0.182] p 1 | -0.131 [-0.261, -0.003] p 0.22 | -0.078 [-0.196, +0.056] p 0.904 | -0.006 [-0.107, +0.074] p 1 |
| claim_cue | -0.029 [-0.089, +0.033] p 0.622 | -0.074 [-0.148, -0.003] p 0.378 | +0.011 [-0.057, +0.080] p 1 | -0.045 [-0.120, +0.028] p 1 | +0.019 [-0.070, +0.104] p 1 | -0.048 [-0.159, +0.058] p 1 | -0.035 [-0.123, +0.052] p 1 | -0.035 [-0.099, +0.035] p 0.904 | -0.017 [-0.128, +0.078] p 1 |

### cell_weights (probability scale)

As primary, but each company-term-venue cell has weight 1, so talkative companies do not dominate. Passages used 2118, companies 209, dropped as single-cell companies 99.

| outcome | calls biden to trump 2 | calls trump 1 to trump 2 | calls obama to trump 1 | calls trump 1 to biden | reports biden to trump 2 | calls minus reports biden to trump 2 | calls prepared biden to trump 2 | calls answers biden to trump 2 | calls questions biden to trump 2 |
|---|---|---|---|---|---|---|---|---|---|
| label | -0.150 [-0.241, -0.053] p 0.016 | -0.039 [-0.132, +0.055] p 1 | +0.079 [+0.016, +0.146] p 0.136 | +0.112 [-0.004, +0.221] p 0.427 | +0.091 [-0.042, +0.227] p 1 | -0.241 [-0.406, -0.075] p 0.027 | -0.152 [-0.248, -0.055] p 0.032 | -0.113 [-0.221, +0.002] p 0.495 | -0.185 [-0.344, -0.020] p 0.245 |
| climate_or_carbon | -0.149 [-0.236, -0.059] p <0.001 | +0.019 [-0.070, +0.105] p 1 | +0.042 [-0.029, +0.118] p 1 | +0.168 [+0.057, +0.279] p 0.036 | -0.000 [-0.131, +0.137] p 1 | -0.149 [-0.314, +0.010] p 0.584 | -0.122 [-0.219, -0.017] p 0.114 | -0.111 [-0.225, +0.012] p 0.504 | -0.214 [-0.353, -0.074] p 0.018 |
| explicit_climate | -0.030 [-0.074, +0.004] p 0.474 | -0.012 [-0.048, +0.029] p 1 | +0.017 [-0.015, +0.052] p 1 | +0.018 [-0.020, +0.066] p 1 | -0.030 [-0.126, +0.062] p 1 | -0.000 [-0.106, +0.105] p 1 | -0.000 [-0.039, +0.041] p 1 | -0.037 [-0.086, +0.001] p 0.495 | -0.054 [-0.136, +0.013] p 0.84 |
| central | -0.048 [-0.156, +0.058] p 0.724 | -0.047 [-0.162, +0.068] p 1 | +0.146 [+0.038, +0.259] p 0.081 | +0.000 [-0.115, +0.108] p 1 | +0.049 [-0.080, +0.178] p 1 | -0.096 [-0.251, +0.056] p 1 | -0.180 [-0.269, -0.096] p <0.001 | -0.063 [-0.186, +0.068] p 1 | +0.101 [-0.137, +0.325] p 1 |
| passing_or_boilerplate | +0.094 [-0.027, +0.215] p 0.6 | +0.042 [-0.099, +0.199] p 1 | -0.114 [-0.247, +0.016] p 0.504 | -0.053 [-0.191, +0.100] p 1 | -0.021 [-0.141, +0.093] p 1 | +0.115 [-0.050, +0.283] p 1 | +0.145 [+0.028, +0.258] p 0.105 | +0.095 [-0.064, +0.255] p 1 | +0.042 [-0.177, +0.270] p 1 |
| policy_reference | +0.110 [+0.010, +0.215] p 0.266 | -0.014 [-0.153, +0.114] p 1 | +0.021 [-0.094, +0.133] p 1 | -0.124 [-0.258, -0.001] p 0.36 | +0.081 [-0.021, +0.184] p 1 | +0.029 [-0.115, +0.183] p 1 | +0.031 [-0.058, +0.116] p 1 | +0.025 [-0.088, +0.142] p 1 | +0.273 [+0.059, +0.494] p 0.128 |
| any_anchor | -0.018 [-0.062, +0.022] p 0.724 | -0.021 [-0.062, +0.019] p 1 | +0.015 [-0.028, +0.058] p 1 | -0.002 [-0.059, +0.055] p 1 | -0.030 [-0.166, +0.114] p 1 | +0.012 [-0.141, +0.153] p 1 | -0.037 [-0.100, +0.023] p 0.896 | -0.017 [-0.059, +0.021] p 1 | -0.002 [-0.065, +0.059] p 1 |
| promotional | -0.056 [-0.139, +0.031] p 0.724 | +0.006 [-0.106, +0.117] p 1 | +0.082 [+0.004, +0.164] p 0.315 | +0.061 [-0.047, +0.168] p 1 | -0.116 [-0.238, +0.010] p 0.621 | +0.060 [-0.101, +0.223] p 1 | -0.091 [-0.213, +0.035] p 0.705 | -0.068 [-0.213, +0.084] p 1 | -0.009 [-0.133, +0.104] p 1 |
| claim_cue | -0.044 [-0.101, +0.019] p 0.724 | -0.106 [-0.193, -0.018] p 0.162 | +0.021 [-0.052, +0.091] p 1 | -0.062 [-0.166, +0.041] p 1 | +0.029 [-0.056, +0.112] p 1 | -0.073 [-0.176, +0.031] p 1 | -0.051 [-0.132, +0.037] p 0.896 | -0.036 [-0.117, +0.057] p 1 | -0.046 [-0.146, +0.055] p 1 |

### company_by_venue (probability scale)

Separate company effects per venue: compares each company's calls with its own calls and reports with its own reports. Passages used 1861, companies 181, dropped as single-cell companies 356.

| outcome | calls biden to trump 2 | calls trump 1 to trump 2 | calls obama to trump 1 | calls trump 1 to biden | reports biden to trump 2 | calls minus reports biden to trump 2 | calls prepared biden to trump 2 | calls answers biden to trump 2 | calls questions biden to trump 2 |
|---|---|---|---|---|---|---|---|---|---|
| label | -0.054 [-0.139, +0.021] p 0.966 | -0.018 [-0.115, +0.072] p 1 | +0.083 [+0.037, +0.140] p <0.001 | +0.036 [-0.050, +0.139] p 1 | +0.100 [-0.041, +0.226] p 1 | -0.154 [-0.316, -0.005] p 0.336 | -0.114 [-0.213, -0.025] p 0.112 | -0.085 [-0.163, -0.010] p 0.189 | +0.037 [-0.144, +0.181] p 1 |
| climate_or_carbon | -0.191 [-0.271, -0.096] p <0.001 | -0.109 [-0.191, -0.015] p 0.234 | +0.082 [+0.013, +0.160] p 0.14 | +0.082 [-0.020, +0.187] p 1 | +0.018 [-0.124, +0.159] p 1 | -0.209 [-0.371, -0.037] p 0.153 | -0.091 [-0.176, -0.002] p 0.288 | -0.117 [-0.235, +0.001] p 0.416 | -0.366 [-0.549, -0.148] p <0.001 |
| explicit_climate | -0.055 [-0.115, -0.006] p 0.16 | -0.034 [-0.072, +0.017] p 1 | +0.028 [+0.003, +0.061] p 0.14 | +0.022 [-0.035, +0.088] p 1 | -0.028 [-0.123, +0.067] p 1 | -0.028 [-0.135, +0.078] p 1 | -0.034 [-0.078, +0.007] p 0.456 | -0.036 [-0.084, +0.000] p 0.416 | -0.096 [-0.208, +0.005] p 0.592 |
| central | -0.098 [-0.247, +0.086] p 0.966 | -0.126 [-0.254, +0.035] p 0.938 | +0.160 [+0.032, +0.292] p 0.104 | -0.028 [-0.148, +0.090] p 1 | +0.057 [-0.070, +0.188] p 1 | -0.155 [-0.347, +0.057] p 0.978 | -0.175 [-0.270, -0.077] p 0.009 | -0.105 [-0.263, +0.070] p 0.724 | -0.014 [-0.300, +0.347] p 1 |
| passing_or_boilerplate | +0.116 [-0.047, +0.247] p 0.966 | +0.103 [-0.064, +0.257] p 1 | -0.106 [-0.236, +0.031] p 0.484 | -0.013 [-0.135, +0.111] p 1 | -0.050 [-0.169, +0.067] p 1 | +0.166 [-0.028, +0.344] p 0.623 | +0.131 [+0.018, +0.241] p 0.189 | +0.110 [-0.037, +0.257] p 0.69 | +0.109 [-0.277, +0.410] p 1 |
| policy_reference | +0.047 [-0.044, +0.137] p 0.966 | -0.049 [-0.205, +0.093] p 1 | +0.041 [-0.104, +0.173] p 1 | -0.095 [-0.238, +0.023] p 1 | +0.040 [-0.063, +0.155] p 1 | +0.007 [-0.133, +0.140] p 1 | +0.018 [-0.067, +0.111] p 0.711 | -0.014 [-0.129, +0.102] p 0.818 | +0.135 [-0.083, +0.352] p 1 |
| any_anchor | -0.018 [-0.048, +0.009] p 0.966 | -0.006 [-0.043, +0.028] p 1 | -0.002 [-0.029, +0.025] p 1 | +0.012 [-0.025, +0.050] p 1 | -0.012 [-0.153, +0.123] p 1 | -0.006 [-0.141, +0.142] p 1 | -0.030 [-0.082, +0.018] p 0.711 | -0.016 [-0.039, +0.004] p 0.69 | -0.008 [-0.048, +0.028] p 1 |
| promotional | -0.064 [-0.138, +0.022] p 0.966 | -0.010 [-0.120, +0.105] p 1 | +0.091 [+0.013, +0.177] p 0.14 | +0.054 [-0.049, +0.158] p 1 | -0.121 [-0.252, +0.013] p 0.702 | +0.058 [-0.103, +0.216] p 1 | -0.134 [-0.267, +0.005] p 0.288 | -0.058 [-0.177, +0.078] p 0.758 | +0.001 [-0.076, +0.083] p 1 |
| claim_cue | -0.037 [-0.100, +0.024] p 0.966 | -0.068 [-0.142, +0.004] p 0.536 | +0.014 [-0.053, +0.080] p 1 | -0.030 [-0.100, +0.036] p 1 | -0.006 [-0.104, +0.081] p 1 | -0.031 [-0.138, +0.083] p 1 | -0.052 [-0.148, +0.038] p 0.711 | -0.039 [-0.097, +0.018] p 0.724 | -0.021 [-0.149, +0.075] p 1 |

### no_census (probability scale)

Drops the census strata, which were coded last. Passages used 1148, companies 165, dropped as single-cell companies 89.

| outcome | calls biden to trump 2 | calls trump 1 to trump 2 | calls obama to trump 1 | calls trump 1 to biden | reports biden to trump 2 | calls minus reports biden to trump 2 | calls prepared biden to trump 2 | calls answers biden to trump 2 | calls questions biden to trump 2 |
|---|---|---|---|---|---|---|---|---|---|
| label | -0.139 [-0.243, -0.050] p 0.04 | -0.026 [-0.116, +0.062] p 1 | +0.082 [+0.026, +0.147] p 0.021 | +0.114 [+0.017, +0.231] p 0.12 | +0.106 [-0.027, +0.222] p 0.96 | -0.245 [-0.411, -0.072] p 0.027 | -0.117 [-0.227, -0.008] p 0.198 | -0.183 [-0.292, -0.085] p <0.001 | -0.117 [-0.310, +0.043] p 0.938 |
| climate_or_carbon | -0.189 [-0.280, -0.094] p <0.001 | -0.074 [-0.168, +0.026] p 0.69 | +0.105 [+0.025, +0.192] p 0.045 | +0.116 [+0.017, +0.228] p 0.189 | +0.009 [-0.125, +0.148] p 1 | -0.199 [-0.380, -0.033] p 0.184 | -0.075 [-0.203, +0.049] p 0.654 | -0.193 [-0.358, -0.029] p 0.189 | -0.300 [-0.455, -0.120] p 0.027 |
| explicit_climate | -0.041 [-0.104, +0.009] p 0.34 | -0.029 [-0.067, +0.017] p 0.804 | +0.039 [-0.001, +0.085] p 0.18 | +0.012 [-0.042, +0.071] p 1 | -0.037 [-0.128, +0.055] p 1 | -0.003 [-0.113, +0.104] p 1 | -0.038 [-0.092, +0.003] p 0.415 | -0.045 [-0.110, +0.001] p 0.378 | -0.039 [-0.167, +0.058] p 1 |
| central | -0.116 [-0.224, +0.005] p 0.34 | -0.146 [-0.256, -0.016] p 0.152 | +0.220 [+0.117, +0.333] p <0.001 | -0.029 [-0.149, +0.088] p 1 | +0.050 [-0.074, +0.177] p 1 | -0.166 [-0.336, +0.006] p 0.396 | -0.157 [-0.280, -0.040] p 0.048 | -0.242 [-0.388, -0.090] p 0.008 | +0.050 [-0.193, +0.331] p 1 |
| passing_or_boilerplate | +0.129 [-0.014, +0.256] p 0.34 | +0.142 [-0.008, +0.283] p 0.396 | -0.172 [-0.280, -0.066] p <0.001 | +0.013 [-0.138, +0.150] p 1 | -0.047 [-0.171, +0.066] p 1 | +0.176 [+0.002, +0.357] p 0.336 | +0.157 [+0.018, +0.300] p 0.189 | +0.140 [-0.050, +0.356] p 0.79 | +0.089 [-0.191, +0.338] p 1 |
| policy_reference | +0.150 [+0.046, +0.266] p 0.04 | -0.029 [-0.155, +0.096] p 1 | +0.073 [-0.048, +0.190] p 0.302 | -0.179 [-0.309, -0.071] p 0.027 | +0.043 [-0.057, +0.149] p 1 | +0.107 [-0.039, +0.264] p 0.735 | +0.073 [-0.051, +0.202] p 0.654 | +0.105 [-0.061, +0.266] p 0.816 | +0.272 [+0.079, +0.499] p 0.056 |
| any_anchor | -0.005 [-0.046, +0.033] p 0.806 | -0.037 [-0.076, -0.001] p 0.308 | +0.038 [+0.001, +0.082] p 0.168 | -0.032 [-0.078, +0.010] p 0.888 | -0.010 [-0.148, +0.129] p 1 | +0.005 [-0.143, +0.151] p 1 | +0.001 [-0.075, +0.075] p 0.966 | -0.028 [-0.078, +0.015] p 0.816 | +0.011 [-0.064, +0.082] p 1 |
| promotional | -0.117 [-0.215, -0.028] p 0.078 | -0.047 [-0.155, +0.062] p 1 | +0.132 [+0.036, +0.222] p 0.03 | +0.070 [-0.024, +0.176] p 0.888 | -0.106 [-0.228, +0.019] p 0.792 | -0.011 [-0.184, +0.145] p 1 | -0.267 [-0.436, -0.104] p 0.018 | -0.124 [-0.350, +0.100] p 0.816 | +0.041 [-0.051, +0.116] p 1 |
| claim_cue | -0.061 [-0.140, +0.018] p 0.34 | -0.097 [-0.171, -0.028] p 0.072 | +0.047 [-0.017, +0.105] p 0.302 | -0.036 [-0.108, +0.036] p 1 | +0.020 [-0.070, +0.112] p 1 | -0.081 [-0.199, +0.028] p 0.735 | -0.082 [-0.187, +0.024] p 0.544 | -0.028 [-0.134, +0.077] p 0.816 | -0.073 [-0.231, +0.061] p 1 |

### sector_split (probability scale)

Adds a term-by-sector-group interaction: utilities and energy against all other sectors. Passages used 2118, companies 209, dropped as single-cell companies 99.

| outcome | calls biden to trump 2 | calls trump 1 to trump 2 | calls obama to trump 1 | calls trump 1 to biden | reports biden to trump 2 | calls minus reports biden to trump 2 | calls prepared biden to trump 2 | calls answers biden to trump 2 | calls questions biden to trump 2 | calls biden to trump 2  utilities energy | calls biden to trump 2  other | calls biden to trump 2  difference |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| label | -0.084 [-0.158, -0.022] p 0.106 | -0.035 [-0.113, +0.037] p 1 | +0.085 [+0.038, +0.135] p <0.001 | +0.050 [-0.030, +0.138] p 1 | +0.069 [-0.162, +0.280] p 1 | -0.153 [-0.381, +0.076] p 1 | -0.093 [-0.177, -0.007] p 0.204 | -0.094 [-0.166, -0.026] p 0.072 | -0.066 [-0.196, +0.034] p 1 | -0.046 [-0.123, +0.027] p 1 | -0.123 [-0.234, -0.035] p 0.048 | +0.077 [-0.030, +0.194] p 1 |
| climate_or_carbon | -0.128 [-0.204, -0.049] p 0.0279 | -0.023 [-0.101, +0.063] p 1 | +0.079 [+0.009, +0.145] p 0.168 | +0.105 [+0.013, +0.205] p 0.192 | +0.036 [-0.183, +0.214] p 1 | -0.165 [-0.363, +0.067] p 1 | -0.106 [-0.183, -0.022] p 0.088 | -0.101 [-0.217, +0.032] p 0.645 | -0.178 [-0.300, -0.047] p 0.0459 | -0.104 [-0.217, +0.005] p 0.522 | -0.153 [-0.237, -0.049] p 0.036 | +0.049 [-0.090, +0.185] p 1 |
| explicit_climate | -0.034 [-0.075, -0.002] p 0.239 | -0.013 [-0.051, +0.033] p 1 | +0.032 [+0.001, +0.070] p 0.18 | +0.021 [-0.028, +0.080] p 1 | -0.077 [-0.201, +0.014] p 0.936 | +0.043 [-0.061, +0.172] p 1 | -0.029 [-0.068, +0.011] p 0.68 | -0.037 [-0.084, -0.002] p 0.288 | -0.037 [-0.094, +0.015] p 1 | -0.016 [-0.048, +0.015] p 1 | -0.052 [-0.110, -0.005] p 0.217 | +0.036 [-0.009, +0.087] p 1 |
| central | -0.118 [-0.256, +0.013] p 0.418 | -0.121 [-0.254, +0.008] p 0.554 | +0.178 [+0.070, +0.286] p 0.04 | -0.003 [-0.105, +0.101] p 1 | +0.027 [-0.241, +0.260] p 1 | -0.146 [-0.398, +0.155] p 1 | -0.184 [-0.279, -0.089] p <0.001 | -0.149 [-0.302, +0.023] p 0.564 | -0.022 [-0.300, +0.250] p 1 | -0.167 [-0.387, +0.027] p 0.611 | -0.070 [-0.202, +0.085] p 1 | -0.097 [-0.352, +0.123] p 1 |
| passing_or_boilerplate | +0.149 [+0.022, +0.283] p 0.136 | +0.125 [-0.027, +0.292] p 0.742 | -0.143 [-0.251, -0.021] p 0.168 | -0.025 [-0.145, +0.097] p 1 | -0.060 [-0.308, +0.229] p 1 | +0.210 [-0.115, +0.496] p 1 | +0.140 [+0.023, +0.250] p 0.119 | +0.156 [-0.021, +0.322] p 0.546 | +0.151 [-0.123, +0.410] p 1 | +0.195 [-0.011, +0.410] p 0.522 | +0.103 [-0.029, +0.227] p 0.68 | +0.092 [-0.134, +0.334] p 1 |
| policy_reference | +0.052 [-0.052, +0.159] p 0.712 | -0.071 [-0.234, +0.057] p 1 | +0.044 [-0.086, +0.161] p 0.966 | -0.123 [-0.255, -0.018] p 0.189 | +0.069 [-0.157, +0.287] p 1 | -0.016 [-0.252, +0.217] p 1 | +0.028 [-0.069, +0.124] p 0.876 | -0.031 [-0.145, +0.094] p 1 | +0.160 [-0.160, +0.401] p 1 | +0.009 [-0.165, +0.182] p 1 | +0.095 [+0.003, +0.213] p 0.282 | -0.086 [-0.293, +0.098] p 1 |
| any_anchor | -0.011 [-0.041, +0.019] p 0.712 | -0.019 [-0.054, +0.015] p 1 | +0.015 [-0.015, +0.046] p 0.966 | -0.008 [-0.048, +0.034] p 1 | -0.055 [-0.247, +0.124] p 1 | +0.044 [-0.135, +0.240] p 1 | -0.018 [-0.060, +0.029] p 0.876 | -0.013 [-0.042, +0.013] p 1 | -0.003 [-0.050, +0.044] p 1 | -0.008 [-0.037, +0.023] p 1 | -0.015 [-0.056, +0.026] p 1 | +0.007 [-0.032, +0.047] p 1 |
| promotional | -0.066 [-0.145, +0.018] p 0.465 | -0.010 [-0.121, +0.108] p 1 | +0.090 [+0.005, +0.182] p 0.18 | +0.056 [-0.044, +0.159] p 1 | -0.162 [-0.345, +0.005] p 0.504 | +0.096 [-0.089, +0.311] p 1 | -0.143 [-0.279, -0.011] p 0.204 | -0.057 [-0.181, +0.075] p 1 | +0.003 [-0.086, +0.092] p 1 | -0.062 [-0.167, +0.055] p 1 | -0.070 [-0.162, +0.021] p 0.68 | +0.008 [-0.116, +0.146] p 1 |
| claim_cue | -0.042 [-0.095, +0.012] p 0.465 | -0.085 [-0.151, -0.017] p 0.0639 | +0.009 [-0.061, +0.074] p 0.966 | -0.043 [-0.116, +0.030] p 1 | -0.044 [-0.133, +0.035] p 1 | +0.001 [-0.096, +0.102] p 1 | -0.042 [-0.120, +0.031] p 0.876 | -0.044 [-0.109, +0.035] p 1 | -0.041 [-0.134, +0.037] p 1 | -0.080 [-0.142, -0.014] p 0.175 | -0.005 [-0.084, +0.070] p 1 | -0.075 [-0.160, +0.017] p 1 |

### conditional_logit (log-odds scale)

Logit conditioned on company, for binary outcomes near 0 or 1 where a linear model fits poorly. Passages used 2118, companies 209, dropped as single-cell companies 99.

| outcome | calls biden to trump 2 | calls trump 1 to trump 2 | calls obama to trump 1 | calls trump 1 to biden | reports biden to trump 2 | calls minus reports biden to trump 2 | calls prepared biden to trump 2 | calls answers biden to trump 2 | calls questions biden to trump 2 |
|---|---|---|---|---|---|---|---|---|---|
| label | -0.783 [-1.677, -0.262] p <0.001 | -0.037 [-1.235, +0.697] p 1 | +3.870 [+2.647, +8.789] p <0.001 | +0.745 [+0.224, +1.554] p 0.036 | +0.501 [-0.062, +1.120] p 0.935 | -1.284 [-2.416, -0.487] p <0.001 | -0.652 [-1.247, -0.037] p 0.282 | -1.063 [-1.907, -0.220] p 0.0729 | -0.634 [-2.679, +0.450] p 1 |
| climate_or_carbon | -3.338 [-9.007, -2.768] p <0.001 | -2.470 [-8.267, -1.656] p 0.225 | +0.564 [-0.376, +8.068] p 0.567 | +0.868 [+0.395, +1.580] p 0.036 | +0.038 [-0.524, +0.611] p 1 | -3.376 [-9.340, -2.645] p <0.001 | -0.484 [-0.974, +0.071] p 0.554 | -0.472 [-1.329, +0.232] p 0.944 | -9.059 [-26.322, -7.518] p <0.001 |
| explicit_climate | -4.181 [-12.664, -2.546] p 0.028 | +0.433 [-6.395, +4.928] p 1 | +3.510 [+1.351, +14.707] p 0.032 | +4.614 [+1.761, +11.096] p 0.17 | -0.323 [-1.134, +0.423] p 1 | -3.858 [-12.035, -2.103] p 0.028 | -0.495 [-2.342, +0.433] p 1 | -0.796 [-21.417, -0.145] p 0.226 | -11.252 [-20.603, -2.739] p 0.267 |
| central | -0.602 [-1.193, -0.071] p 0.128 | -0.717 [-1.193, -0.216] p 0.072 | +0.961 [+0.385, +1.831] p 0.032 | -0.115 [-0.496, +0.256] p 1 | +0.216 [-0.287, +0.768] p 1 | -0.818 [-1.636, -0.078] p 0.12 | -1.319 [-2.036, -0.688] p <0.001 | -0.539 [-1.324, +0.127] p 0.768 | +0.052 [-0.908, +1.329] p 1 |
| passing_or_boilerplate | +0.545 [+0.095, +0.948] p 0.096 | +0.496 [+0.083, +0.917] p 0.072 | -0.606 [-1.181, -0.025] p 0.26 | -0.049 [-0.478, +0.338] p 1 | -0.195 [-0.812, +0.396] p 1 | +0.740 [-0.068, +1.494] p 0.224 | +0.565 [+0.060, +1.056] p 0.16 | +0.484 [-0.035, +1.053] p 0.532 | +0.586 [-0.454, +1.483] p 1 |
| policy_reference | +0.461 [-0.025, +0.990] p 0.192 | +0.000 [-0.620, +0.564] p 1 | +0.087 [-0.625, +0.731] p 1 | -0.461 [-1.016, +0.017] p 0.38 | +0.381 [-0.350, +1.284] p 1 | +0.080 [-0.912, +0.933] p 0.904 | +0.108 [-0.467, +0.594] p 1 | -0.026 [-0.657, +0.578] p 1 | +1.302 [+0.285, +2.517] p 0.084 |
| any_anchor | -3.281 [-5.619, +5.151] p 0.526 | -3.313 [-5.715, +1.657] p 1 | -0.070 [-4.843, +3.979] p 1 | -0.031 [-6.393, +4.006] p 1 | -0.022 [-0.608, +0.547] p 1 | -3.260 [-5.529, +5.099] p 0.802 | -0.005 [-0.804, +0.715] p 1 | -9.897 [-17.858, +8.965] p 1 | +0.058 [-1.036, +7.715] p 1 |
| promotional | +2.318 [+0.234, +4.768] p 0.122 | +1.203 [-1.167, +3.700] p 1 | -2.195 [-4.483, -0.152] p 0.22 | -1.114 [-2.455, +0.278] p 0.636 | -0.480 [-1.022, +0.039] p 0.66 | +2.797 [+0.480, +5.437] p 0.0486 | -0.416 [-0.975, +0.123] p 0.693 | -0.356 [-1.214, +0.523] p 1 | +7.726 [+1.823, +15.250] p <0.001 |
| claim_cue | -0.307 [-6.305, +0.484] p 0.526 | +1.886 [-0.636, +6.414] p 1 | -2.062 [-5.486, +0.359] p 0.567 | +2.193 [+1.698, +8.441] p 0.0847 | +0.147 [-0.670, +0.950] p 1 | -0.455 [-6.524, +0.760] p 0.802 | -0.247 [-0.882, +0.238] p 1 | -0.396 [-1.887, +0.600] p 1 | -0.279 [-17.200, +1.550] p 1 |

<!-- /tables -->
