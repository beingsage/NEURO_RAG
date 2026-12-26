# Iteration 014 cross-modal alignment and hidden-payload audit

Run: `20261223T162335Z`
Development seeds: `[0, 1]`; fresh evaluation seeds: `[20, 21, 22]`
Loads: `[8, 16]`

Identity is ranked only from cue-side representations against stored cue-side keys. Payload predictions are scored after retrieval; hidden target values never select candidates.

## Final-load payload metrics

| Model | Condition | City exact | Department exact | Salary MAE | Within $10k | Balanced loss |
|---|---|---:|---:|---:|---:|---:|
| `ca3_binary_support/direct_cue` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_binary_support/direct_cue` | corruption_20pct | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_binary_support/direct_cue` | hard_negative | 0.146 | 0.062 | $89,808 | 0.062 | 0.703 |
| `ca3_binary_support/full_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $1,689 | 1.000 | 0.005 |
| `ca3_binary_support/full_write/batch_ridge` | clean | 0.542 | 0.708 | $37,886 | 0.167 | 0.295 |
| `ca3_binary_support/full_write/batch_ridge` | corruption_20pct | 0.375 | 0.542 | $40,248 | 0.208 | 0.385 |
| `ca3_binary_support/full_write/batch_ridge` | hard_negative | 0.521 | 0.521 | $37,313 | 0.188 | 0.346 |
| `ca3_binary_support/full_write/online_tuned` | stored_example_fit | 0.333 | 1.000 | $87,504 | 0.104 | 0.415 |
| `ca3_binary_support/full_write/online_tuned` | clean | 0.333 | 0.688 | $87,512 | 0.104 | 0.493 |
| `ca3_binary_support/full_write/online_tuned` | corruption_20pct | 0.333 | 0.562 | $87,622 | 0.104 | 0.525 |
| `ca3_binary_support/full_write/online_tuned` | hard_negative | 0.333 | 0.562 | $87,519 | 0.104 | 0.525 |
| `ca3_binary_support/full_write/rls` | stored_example_fit | 0.958 | 1.000 | $32,724 | 0.188 | 0.103 |
| `ca3_binary_support/full_write/rls` | clean | 0.521 | 0.750 | $41,187 | 0.188 | 0.299 |
| `ca3_binary_support/full_write/rls` | corruption_20pct | 0.375 | 0.562 | $41,470 | 0.125 | 0.383 |
| `ca3_binary_support/full_write/rls` | hard_negative | 0.438 | 0.604 | $41,845 | 0.146 | 0.358 |
| `ca3_binary_support/full_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_binary_support/full_write/static_association` | clean | 0.854 | 0.833 | $9,365 | 0.854 | 0.105 |
| `ca3_binary_support/full_write/static_association` | corruption_20pct | 0.729 | 0.729 | $17,845 | 0.750 | 0.186 |
| `ca3_binary_support/full_write/static_association` | hard_negative | 0.708 | 0.667 | $23,139 | 0.708 | 0.222 |
| `ca3_binary_support/masked_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $2,338 | 1.000 | 0.007 |
| `ca3_binary_support/masked_write/batch_ridge` | clean | 0.792 | 0.875 | $29,189 | 0.271 | 0.166 |
| `ca3_binary_support/masked_write/batch_ridge` | corruption_20pct | 0.625 | 0.708 | $31,725 | 0.292 | 0.257 |
| `ca3_binary_support/masked_write/batch_ridge` | hard_negative | 0.625 | 0.688 | $33,495 | 0.229 | 0.267 |
| `ca3_binary_support/masked_write/online_tuned` | stored_example_fit | 0.333 | 1.000 | $87,540 | 0.104 | 0.415 |
| `ca3_binary_support/masked_write/online_tuned` | clean | 0.333 | 0.750 | $87,518 | 0.104 | 0.478 |
| `ca3_binary_support/masked_write/online_tuned` | corruption_20pct | 0.333 | 0.646 | $87,625 | 0.104 | 0.504 |
| `ca3_binary_support/masked_write/online_tuned` | hard_negative | 0.333 | 0.646 | $87,534 | 0.104 | 0.504 |
| `ca3_binary_support/masked_write/rls` | stored_example_fit | 1.000 | 1.000 | $34,987 | 0.229 | 0.099 |
| `ca3_binary_support/masked_write/rls` | clean | 0.562 | 0.896 | $39,969 | 0.125 | 0.249 |
| `ca3_binary_support/masked_write/rls` | corruption_20pct | 0.542 | 0.708 | $40,537 | 0.104 | 0.303 |
| `ca3_binary_support/masked_write/rls` | hard_negative | 0.479 | 0.792 | $41,731 | 0.125 | 0.301 |
| `ca3_binary_support/masked_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_binary_support/masked_write/static_association` | clean | 0.854 | 0.833 | $9,365 | 0.854 | 0.105 |
| `ca3_binary_support/masked_write/static_association` | corruption_20pct | 0.729 | 0.729 | $17,845 | 0.750 | 0.186 |
| `ca3_binary_support/masked_write/static_association` | hard_negative | 0.708 | 0.667 | $23,139 | 0.708 | 0.222 |
| `ca3_rate/direct_cue` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_rate/direct_cue` | corruption_20pct | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_rate/direct_cue` | hard_negative | 0.146 | 0.062 | $89,808 | 0.062 | 0.703 |
| `ca3_rate/full_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $2,139 | 1.000 | 0.006 |
| `ca3_rate/full_write/batch_ridge` | clean | 0.562 | 0.604 | $38,159 | 0.188 | 0.317 |
| `ca3_rate/full_write/batch_ridge` | corruption_20pct | 0.562 | 0.500 | $44,340 | 0.208 | 0.360 |
| `ca3_rate/full_write/batch_ridge` | hard_negative | 0.542 | 0.500 | $40,278 | 0.208 | 0.354 |
| `ca3_rate/full_write/online_tuned` | stored_example_fit | 0.375 | 0.104 | $44,399 | 0.125 | 0.506 |
| `ca3_rate/full_write/online_tuned` | clean | 0.312 | 0.104 | $45,093 | 0.125 | 0.524 |
| `ca3_rate/full_write/online_tuned` | corruption_20pct | 0.292 | 0.104 | $45,042 | 0.146 | 0.529 |
| `ca3_rate/full_write/online_tuned` | hard_negative | 0.292 | 0.104 | $45,008 | 0.125 | 0.529 |
| `ca3_rate/full_write/rls` | stored_example_fit | 0.917 | 1.000 | $32,768 | 0.208 | 0.114 |
| `ca3_rate/full_write/rls` | clean | 0.542 | 0.542 | $41,264 | 0.167 | 0.346 |
| `ca3_rate/full_write/rls` | corruption_20pct | 0.458 | 0.521 | $41,914 | 0.208 | 0.374 |
| `ca3_rate/full_write/rls` | hard_negative | 0.458 | 0.479 | $40,840 | 0.167 | 0.382 |
| `ca3_rate/full_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_rate/full_write/static_association` | clean | 0.667 | 0.625 | $20,618 | 0.667 | 0.236 |
| `ca3_rate/full_write/static_association` | corruption_20pct | 0.625 | 0.562 | $23,205 | 0.646 | 0.269 |
| `ca3_rate/full_write/static_association` | hard_negative | 0.625 | 0.562 | $24,148 | 0.604 | 0.272 |
| `ca3_rate/masked_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $3,155 | 0.958 | 0.009 |
| `ca3_rate/masked_write/batch_ridge` | clean | 0.646 | 0.688 | $29,106 | 0.312 | 0.249 |
| `ca3_rate/masked_write/batch_ridge` | corruption_20pct | 0.542 | 0.521 | $37,001 | 0.229 | 0.339 |
| `ca3_rate/masked_write/batch_ridge` | hard_negative | 0.562 | 0.583 | $30,720 | 0.208 | 0.301 |
| `ca3_rate/masked_write/online_tuned` | stored_example_fit | 0.333 | 1.000 | $87,531 | 0.104 | 0.415 |
| `ca3_rate/masked_write/online_tuned` | clean | 0.333 | 0.562 | $87,521 | 0.104 | 0.525 |
| `ca3_rate/masked_write/online_tuned` | corruption_20pct | 0.333 | 0.542 | $87,614 | 0.104 | 0.530 |
| `ca3_rate/masked_write/online_tuned` | hard_negative | 0.333 | 0.500 | $87,526 | 0.104 | 0.540 |
| `ca3_rate/masked_write/rls` | stored_example_fit | 0.729 | 1.000 | $34,984 | 0.188 | 0.167 |
| `ca3_rate/masked_write/rls` | clean | 0.583 | 0.646 | $40,077 | 0.125 | 0.307 |
| `ca3_rate/masked_write/rls` | corruption_20pct | 0.562 | 0.583 | $40,557 | 0.167 | 0.329 |
| `ca3_rate/masked_write/rls` | hard_negative | 0.521 | 0.625 | $40,142 | 0.125 | 0.328 |
| `ca3_rate/masked_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_rate/masked_write/static_association` | clean | 0.667 | 0.625 | $20,618 | 0.667 | 0.236 |
| `ca3_rate/masked_write/static_association` | corruption_20pct | 0.625 | 0.562 | $23,205 | 0.646 | 0.269 |
| `ca3_rate/masked_write/static_association` | hard_negative | 0.625 | 0.562 | $24,148 | 0.604 | 0.272 |
| `ca3_temporal_active/direct_cue` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_temporal_active/direct_cue` | corruption_20pct | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_temporal_active/direct_cue` | hard_negative | 0.146 | 0.062 | $89,808 | 0.062 | 0.703 |
| `ca3_temporal_active/full_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $1,559 | 1.000 | 0.004 |
| `ca3_temporal_active/full_write/batch_ridge` | clean | 0.542 | 0.667 | $36,730 | 0.146 | 0.302 |
| `ca3_temporal_active/full_write/batch_ridge` | corruption_20pct | 0.458 | 0.500 | $37,288 | 0.208 | 0.366 |
| `ca3_temporal_active/full_write/batch_ridge` | hard_negative | 0.500 | 0.500 | $38,120 | 0.229 | 0.358 |
| `ca3_temporal_active/full_write/online_tuned` | stored_example_fit | 0.333 | 1.000 | $87,528 | 0.104 | 0.415 |
| `ca3_temporal_active/full_write/online_tuned` | clean | 0.333 | 0.604 | $87,526 | 0.104 | 0.514 |
| `ca3_temporal_active/full_write/online_tuned` | corruption_20pct | 0.333 | 0.500 | $87,628 | 0.104 | 0.541 |
| `ca3_temporal_active/full_write/online_tuned` | hard_negative | 0.333 | 0.458 | $87,533 | 0.104 | 0.551 |
| `ca3_temporal_active/full_write/rls` | stored_example_fit | 0.979 | 1.000 | $32,563 | 0.167 | 0.098 |
| `ca3_temporal_active/full_write/rls` | clean | 0.479 | 0.688 | $41,564 | 0.146 | 0.326 |
| `ca3_temporal_active/full_write/rls` | corruption_20pct | 0.438 | 0.583 | $41,579 | 0.104 | 0.363 |
| `ca3_temporal_active/full_write/rls` | hard_negative | 0.479 | 0.458 | $41,448 | 0.167 | 0.383 |
| `ca3_temporal_active/full_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_temporal_active/full_write/static_association` | clean | 0.729 | 0.646 | $24,373 | 0.688 | 0.225 |
| `ca3_temporal_active/full_write/static_association` | corruption_20pct | 0.771 | 0.667 | $27,328 | 0.688 | 0.218 |
| `ca3_temporal_active/full_write/static_association` | hard_negative | 0.708 | 0.625 | $24,462 | 0.688 | 0.236 |
| `ca3_temporal_active/masked_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $1,555 | 1.000 | 0.004 |
| `ca3_temporal_active/masked_write/batch_ridge` | clean | 0.729 | 0.729 | $34,181 | 0.146 | 0.233 |
| `ca3_temporal_active/masked_write/batch_ridge` | corruption_20pct | 0.542 | 0.667 | $34,808 | 0.229 | 0.297 |
| `ca3_temporal_active/masked_write/batch_ridge` | hard_negative | 0.479 | 0.583 | $36,702 | 0.167 | 0.339 |
| `ca3_temporal_active/masked_write/online_tuned` | stored_example_fit | 0.333 | 1.000 | $87,558 | 0.104 | 0.415 |
| `ca3_temporal_active/masked_write/online_tuned` | clean | 0.333 | 0.646 | $87,535 | 0.104 | 0.504 |
| `ca3_temporal_active/masked_write/online_tuned` | corruption_20pct | 0.333 | 0.542 | $87,635 | 0.104 | 0.530 |
| `ca3_temporal_active/masked_write/online_tuned` | hard_negative | 0.333 | 0.604 | $87,547 | 0.104 | 0.514 |
| `ca3_temporal_active/masked_write/rls` | stored_example_fit | 1.000 | 1.000 | $32,879 | 0.167 | 0.093 |
| `ca3_temporal_active/masked_write/rls` | clean | 0.646 | 0.792 | $40,052 | 0.167 | 0.254 |
| `ca3_temporal_active/masked_write/rls` | corruption_20pct | 0.562 | 0.667 | $40,547 | 0.146 | 0.308 |
| `ca3_temporal_active/masked_write/rls` | hard_negative | 0.583 | 0.646 | $40,759 | 0.167 | 0.309 |
| `ca3_temporal_active/masked_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ca3_temporal_active/masked_write/static_association` | clean | 0.729 | 0.646 | $24,373 | 0.688 | 0.225 |
| `ca3_temporal_active/masked_write/static_association` | corruption_20pct | 0.771 | 0.667 | $27,328 | 0.688 | 0.218 |
| `ca3_temporal_active/masked_write/static_association` | hard_negative | 0.708 | 0.625 | $24,462 | 0.688 | 0.236 |
| `dg/direct_cue` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `dg/direct_cue` | corruption_20pct | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `dg/direct_cue` | hard_negative | 0.146 | 0.062 | $89,808 | 0.062 | 0.703 |
| `dg/full_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $812 | 1.000 | 0.002 |
| `dg/full_write/batch_ridge` | clean | 0.667 | 0.792 | $35,831 | 0.125 | 0.237 |
| `dg/full_write/batch_ridge` | corruption_20pct | 0.708 | 0.688 | $35,403 | 0.250 | 0.252 |
| `dg/full_write/batch_ridge` | hard_negative | 0.458 | 0.667 | $36,510 | 0.250 | 0.322 |
| `dg/full_write/online_tuned` | stored_example_fit | 0.417 | 1.000 | $73,156 | 0.104 | 0.354 |
| `dg/full_write/online_tuned` | clean | 0.333 | 0.729 | $74,120 | 0.125 | 0.445 |
| `dg/full_write/online_tuned` | corruption_20pct | 0.354 | 0.646 | $74,287 | 0.125 | 0.461 |
| `dg/full_write/online_tuned` | hard_negative | 0.333 | 0.667 | $74,239 | 0.125 | 0.461 |
| `dg/full_write/rls` | stored_example_fit | 1.000 | 1.000 | $25,242 | 0.208 | 0.072 |
| `dg/full_write/rls` | clean | 0.708 | 0.792 | $41,103 | 0.083 | 0.242 |
| `dg/full_write/rls` | corruption_20pct | 0.729 | 0.688 | $41,539 | 0.083 | 0.264 |
| `dg/full_write/rls` | hard_negative | 0.479 | 0.646 | $41,531 | 0.083 | 0.337 |
| `dg/full_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `dg/full_write/static_association` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `dg/full_write/static_association` | corruption_20pct | 0.958 | 0.958 | $1,577 | 0.958 | 0.025 |
| `dg/full_write/static_association` | hard_negative | 0.875 | 0.833 | $11,006 | 0.833 | 0.104 |
| `dg/masked_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $1,334 | 1.000 | 0.004 |
| `dg/masked_write/batch_ridge` | clean | 0.938 | 1.000 | $20,865 | 0.312 | 0.075 |
| `dg/masked_write/batch_ridge` | corruption_20pct | 0.917 | 0.958 | $23,442 | 0.229 | 0.098 |
| `dg/masked_write/batch_ridge` | hard_negative | 0.750 | 0.812 | $28,740 | 0.167 | 0.191 |
| `dg/masked_write/online_tuned` | stored_example_fit | 0.458 | 0.917 | $56,714 | 0.167 | 0.317 |
| `dg/masked_write/online_tuned` | clean | 0.458 | 0.896 | $58,005 | 0.146 | 0.326 |
| `dg/masked_write/online_tuned` | corruption_20pct | 0.417 | 0.812 | $58,525 | 0.146 | 0.359 |
| `dg/masked_write/online_tuned` | hard_negative | 0.458 | 0.708 | $58,468 | 0.146 | 0.374 |
| `dg/masked_write/rls` | stored_example_fit | 0.979 | 1.000 | $31,052 | 0.104 | 0.093 |
| `dg/masked_write/rls` | clean | 0.917 | 0.979 | $34,460 | 0.104 | 0.124 |
| `dg/masked_write/rls` | corruption_20pct | 0.875 | 0.958 | $36,050 | 0.104 | 0.144 |
| `dg/masked_write/rls` | hard_negative | 0.750 | 0.917 | $37,613 | 0.104 | 0.190 |
| `dg/masked_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `dg/masked_write/static_association` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `dg/masked_write/static_association` | corruption_20pct | 0.958 | 0.958 | $1,577 | 0.958 | 0.025 |
| `dg/masked_write/static_association` | hard_negative | 0.875 | 0.833 | $11,006 | 0.833 | 0.104 |
| `ec/direct_cue` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/direct_cue` | corruption_20pct | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/direct_cue` | hard_negative | 0.146 | 0.062 | $89,808 | 0.062 | 0.703 |
| `ec/full_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $1,009 | 1.000 | 0.003 |
| `ec/full_write/batch_ridge` | clean | 0.854 | 0.979 | $36,909 | 0.229 | 0.147 |
| `ec/full_write/batch_ridge` | corruption_20pct | 0.625 | 0.896 | $38,373 | 0.188 | 0.229 |
| `ec/full_write/batch_ridge` | hard_negative | 0.708 | 0.896 | $40,752 | 0.125 | 0.215 |
| `ec/full_write/online_tuned` | stored_example_fit | 0.354 | 1.000 | $84,266 | 0.125 | 0.401 |
| `ec/full_write/online_tuned` | clean | 0.354 | 0.917 | $84,279 | 0.125 | 0.422 |
| `ec/full_write/online_tuned` | corruption_20pct | 0.333 | 0.917 | $84,458 | 0.125 | 0.427 |
| `ec/full_write/online_tuned` | hard_negative | 0.354 | 0.875 | $84,239 | 0.125 | 0.432 |
| `ec/full_write/rls` | stored_example_fit | 1.000 | 1.000 | $23,503 | 0.250 | 0.067 |
| `ec/full_write/rls` | clean | 0.750 | 0.958 | $38,696 | 0.167 | 0.183 |
| `ec/full_write/rls` | corruption_20pct | 0.708 | 0.938 | $40,164 | 0.104 | 0.203 |
| `ec/full_write/rls` | hard_negative | 0.604 | 1.000 | $39,660 | 0.188 | 0.212 |
| `ec/full_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/full_write/static_association` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/full_write/static_association` | corruption_20pct | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/full_write/static_association` | hard_negative | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/masked_write/batch_ridge` | stored_example_fit | 1.000 | 1.000 | $9,898 | 0.750 | 0.028 |
| `ec/masked_write/batch_ridge` | clean | 1.000 | 1.000 | $9,898 | 0.750 | 0.028 |
| `ec/masked_write/batch_ridge` | corruption_20pct | 0.729 | 0.896 | $32,755 | 0.229 | 0.187 |
| `ec/masked_write/batch_ridge` | hard_negative | 0.917 | 0.958 | $33,588 | 0.146 | 0.127 |
| `ec/masked_write/online_tuned` | stored_example_fit | 0.333 | 1.000 | $82,282 | 0.125 | 0.400 |
| `ec/masked_write/online_tuned` | clean | 0.333 | 1.000 | $82,282 | 0.125 | 0.400 |
| `ec/masked_write/online_tuned` | corruption_20pct | 0.333 | 0.979 | $82,542 | 0.125 | 0.406 |
| `ec/masked_write/online_tuned` | hard_negative | 0.333 | 1.000 | $82,240 | 0.125 | 0.400 |
| `ec/masked_write/rls` | stored_example_fit | 0.854 | 1.000 | $35,641 | 0.146 | 0.138 |
| `ec/masked_write/rls` | clean | 0.854 | 1.000 | $35,641 | 0.146 | 0.138 |
| `ec/masked_write/rls` | corruption_20pct | 0.729 | 1.000 | $37,441 | 0.104 | 0.174 |
| `ec/masked_write/rls` | hard_negative | 0.750 | 1.000 | $37,267 | 0.167 | 0.168 |
| `ec/masked_write/static_association` | stored_example_fit | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/masked_write/static_association` | clean | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/masked_write/static_association` | corruption_20pct | 1.000 | 1.000 | $0 | 1.000 | 0.000 |
| `ec/masked_write/static_association` | hard_negative | 1.000 | 1.000 | $0 | 1.000 | 0.000 |

## Cue-side identity and ambiguity rejection

| Representation | Condition | Unique identity | Mean rank | Rejection rate | Decision accuracy |
|---|---|---:|---:|---:|---:|
| ec | clean | 1.000 | 1.00 | 0.229 | 0.771 |
| ec | corruption_20pct | 1.000 | 1.00 | 0.458 | 0.542 |
| ec | hard_negative | 1.000 | 1.00 | 0.625 | 0.625 |
| dg | clean | 1.000 | 1.00 | 0.062 | 0.938 |
| dg | corruption_20pct | 0.958 | 1.04 | 0.062 | 0.917 |
| dg | hard_negative | 0.833 | 1.19 | 0.312 | 0.312 |
| ca3_rate | clean | 0.625 | 2.02 | 0.479 | 0.417 |
| ca3_rate | corruption_20pct | 0.562 | 2.27 | 0.458 | 0.375 |
| ca3_rate | hard_negative | 0.562 | 2.35 | 0.646 | 0.646 |
| ca3_binary_support | clean | 0.833 | 1.33 | 0.271 | 0.667 |
| ca3_binary_support | corruption_20pct | 0.729 | 1.48 | 0.396 | 0.521 |
| ca3_binary_support | hard_negative | 0.667 | 1.62 | 0.354 | 0.354 |
| ca3_temporal_active | clean | 0.646 | 2.17 | 0.500 | 0.417 |
| ca3_temporal_active | corruption_20pct | 0.667 | 2.08 | 0.583 | 0.375 |
| ca3_temporal_active | hard_negative | 0.625 | 2.67 | 0.625 | 0.625 |

## Fixed-cohort retention

| Model | Cohort size | Initial-load loss | Final-load loss | Change |
|---|---:|---:|---:|---:|
| `ca3_binary_support/full_write/batch_ridge` | 8 | 0.135 | 0.313 | +0.178 |
| `ca3_binary_support/full_write/online_tuned` | 8 | 0.400 | 0.522 | +0.121 |
| `ca3_binary_support/full_write/rls` | 8 | 0.214 | 0.282 | +0.068 |
| `ca3_binary_support/full_write/static_association` | 8 | 0.000 | 0.000 | +0.000 |
| `ca3_binary_support/masked_write/batch_ridge` | 8 | 0.050 | 0.140 | +0.090 |
| `ca3_binary_support/masked_write/online_tuned` | 8 | 0.369 | 0.407 | +0.038 |
| `ca3_binary_support/masked_write/rls` | 8 | 0.136 | 0.180 | +0.044 |
| `ca3_binary_support/masked_write/static_association` | 8 | 0.000 | 0.000 | +0.000 |
| `ca3_rate/full_write/batch_ridge` | 8 | 0.210 | 0.425 | +0.215 |
| `ca3_rate/full_write/online_tuned` | 8 | 0.451 | 0.574 | +0.123 |
| `ca3_rate/full_write/rls` | 8 | 0.272 | 0.378 | +0.106 |
| `ca3_rate/full_write/static_association` | 8 | 0.115 | 0.240 | +0.125 |
| `ca3_rate/masked_write/batch_ridge` | 8 | 0.121 | 0.247 | +0.126 |
| `ca3_rate/masked_write/online_tuned` | 8 | 0.421 | 0.490 | +0.069 |
| `ca3_rate/masked_write/rls` | 8 | 0.225 | 0.276 | +0.050 |
| `ca3_rate/masked_write/static_association` | 8 | 0.115 | 0.240 | +0.125 |
| `ca3_temporal_active/full_write/batch_ridge` | 8 | 0.147 | 0.288 | +0.141 |
| `ca3_temporal_active/full_write/online_tuned` | 8 | 0.400 | 0.511 | +0.111 |
| `ca3_temporal_active/full_write/rls` | 8 | 0.205 | 0.295 | +0.091 |
| `ca3_temporal_active/full_write/static_association` | 8 | 0.030 | 0.084 | +0.055 |
| `ca3_temporal_active/masked_write/batch_ridge` | 8 | 0.085 | 0.145 | +0.060 |
| `ca3_temporal_active/masked_write/online_tuned` | 8 | 0.379 | 0.428 | +0.049 |
| `ca3_temporal_active/masked_write/rls` | 8 | 0.127 | 0.167 | +0.041 |
| `ca3_temporal_active/masked_write/static_association` | 8 | 0.030 | 0.084 | +0.055 |
| `dg/full_write/batch_ridge` | 8 | 0.119 | 0.322 | +0.203 |
| `dg/full_write/online_tuned` | 8 | 0.371 | 0.452 | +0.081 |
| `dg/full_write/rls` | 8 | 0.155 | 0.295 | +0.140 |
| `dg/full_write/static_association` | 8 | 0.000 | 0.064 | +0.064 |
| `dg/masked_write/batch_ridge` | 8 | 0.023 | 0.125 | +0.103 |
| `dg/masked_write/online_tuned` | 8 | 0.301 | 0.386 | +0.085 |
| `dg/masked_write/rls` | 8 | 0.081 | 0.179 | +0.098 |
| `dg/masked_write/static_association` | 8 | 0.000 | 0.064 | +0.064 |
| `ec/full_write/batch_ridge` | 8 | 0.077 | 0.150 | +0.073 |
| `ec/full_write/online_tuned` | 8 | 0.375 | 0.388 | +0.012 |
| `ec/full_write/rls` | 8 | 0.112 | 0.172 | +0.060 |
| `ec/full_write/static_association` | 8 | 0.000 | 0.000 | +0.000 |
| `ec/masked_write/batch_ridge` | 8 | 0.007 | 0.027 | +0.020 |
| `ec/masked_write/online_tuned` | 8 | 0.352 | 0.361 | +0.010 |
| `ec/masked_write/rls` | 8 | 0.090 | 0.112 | +0.023 |
| `ec/masked_write/static_association` | 8 | 0.000 | 0.000 | +0.000 |

## Resource accounting

All stage readouts use 128-dimensional signed-hash features and the same output layout; feature hashing is parameter-free and costs one accumulation per source feature. The table shows representative EC resources; stage-specific native dimensions and per-seed estimates are retained in the JSON.

| Model | Parameters / covariance scalars | Stored input/target scalars | Projection ops/query | Readout multiply-adds/query | Key comparisons/query | Per-write update/fit estimate |
|---|---:|---:|---:|---:|---:|---:|
| `ec/direct_cue` | 0 | 432 | 0 | 0 | 80 | 27 |
| `ec/full_write/batch_ridge` | 2,838 | 2,400 | 180 | 2,838 | 0 | 2,412,945 |
| `ec/full_write/online_tuned` | 2,838 | 0 | 180 | 2,838 | 0 | 2,838 |
| `ec/full_write/rls` | 19,479 | 0 | 180 | 2,838 | 0 | 16,641 |
| `ec/full_write/static_association` | 0 | 2,400 | 180 | 2,048 | 0 | 150 |

Detailed per-seed payload, fixed-cohort retention, alignment, and resource data are in `seed_*.json`.
