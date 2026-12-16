# Full Benchmark Run

- Run ID: `20261002T100444_194867Z`
- Timestamp UTC: `2026-10-02T10:04:44.195238+00:00`
- Git SHA: `10c03ed`
- Python: `3.13.13`
- Platform: `Linux-7.0.0-28-generic-x86_64-with-glibc2.39`

## Evaluation Summary

| Evaluation | Key Metric | Result |
| --- | --- | --- |
| `encoder_reconstructibility` | age_err=0.45, delay_err=0.00ms | PASS |
| `multimodal_binding` | delta=4, overlap_delta=0.667 | PASS |
| `engram_stability` | mean_jaccard=0.960 | PASS |
| `pattern_separation` | gain=0.194 | PASS |
| `polychronous_binding` | mean_abs_error=0.705ms | PASS |
| `stdp_causality` | real_minus_shuffled=0.0000 | FAIL |
| `system_metrics` | sep=0.000, completion=0.622, false_retrieval=0.750, pure_ca3=True | SUMMARY |
| `cera` |  | PASS |
| `binding_index` |  | PASS |
| `polychronous_binding_gain` | structured=0.705ms, zero=0.049ms, random=0.749ms | PASS |
