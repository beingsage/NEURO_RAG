# Frozen CA3 cue scoring audit

All eight stored excitatory assemblies are scored against each cue's cue-window active cells. Shared-cell count and Jaccard are applied to the identical frozen active sets; the oracle is stimulation matched to the ordinary cue's target recall. `unique_win`, `tie_for_first`, and `loss` are mutually exclusive target outcomes.

| Seed group | Cue source | Scorer | Unique target wins | Ties for first | Losses |
|---|---|---|---:|---:|---:|
| original (0, 1, 2) | ordinary | shared-cell count | 6 | 13 | 5 |
| original (0, 1, 2) | ordinary | Jaccard | 11 | 0 | 13 |
| original (0, 1, 2) | oracle | shared-cell count | 21 | 3 | 0 |
| original (0, 1, 2) | oracle | Jaccard | 20 | 0 | 4 |

- original: 3 ordinary queries are uniquely recovered by count but lost by Jaccard.
- Ordinary Jaccard not-unique / oracle Jaccard unique episodes: s0-e001, s0-e007, s1-e002, s1-e003, s1-e006, s2-e000, s2-e001, s2-e004, s2-e006.
- Ordinary count ties / oracle count unique wins: s0-e001, s0-e003, s0-e004, s1-e000, s1-e004, s1-e006, s2-e000, s2-e001, s2-e003, s2-e004, s2-e006, s2-e007.

### original: perfect-precision ordinary cues that lose under Jaccard

| Episode | Active / target size | Target / best distractor shared count | Count outcome | Jaccard rank | Top Jaccard distractor(s) |
|---|---:|---:|---|---:|---|
| s0-e000 | 28/104 | 28/27 | unique_win | 3 | e003 |
| s0-e001 | 24/103 | 24/24 | tie_for_first | 6 | e003 |
| s1-e002 | 23/96 | 23/22 | unique_win | 4 | e007 |
| s1-e003 | 25/88 | 25/24 | unique_win | 2 | e007 |
| s1-e006 | 18/82 | 18/18 | tie_for_first | 2 | e007 |
| s2-e000 | 23/95 | 23/23 | tie_for_first | 5 | e003, e004 |
| s2-e001 | 24/104 | 24/24 | tie_for_first | 8 | e003, e004 |
| s2-e002 | 17/84 | 17/17 | tie_for_first | 3 | e003 |
| s2-e004 | 20/80 | 20/20 | tie_for_first | 2 | e007 |
| s2-e006 | 10/83 | 10/10 | tie_for_first | 4 | e007 |
| fresh (3, 4, 5) | ordinary | shared-cell count | 8 | 12 | 4 |
| fresh (3, 4, 5) | ordinary | Jaccard | 10 | 0 | 14 |
| fresh (3, 4, 5) | oracle | shared-cell count | 19 | 5 | 0 |
| fresh (3, 4, 5) | oracle | Jaccard | 23 | 0 | 1 |

- fresh: 6 ordinary queries are uniquely recovered by count but lost by Jaccard.
- Ordinary Jaccard not-unique / oracle Jaccard unique episodes: s3-e000, s3-e001, s3-e002, s3-e003, s3-e005, s3-e006, s4-e000, s4-e001, s4-e002, s4-e005, s5-e001, s5-e002, s5-e006.
- Ordinary count ties / oracle count unique wins: s3-e001, s3-e002, s3-e003, s3-e004, s3-e005, s4-e005, s4-e007, s5-e004.

### fresh: perfect-precision ordinary cues that lose under Jaccard

| Episode | Active / target size | Target / best distractor shared count | Count outcome | Jaccard rank | Top Jaccard distractor(s) |
|---|---:|---:|---|---:|---|
| s3-e000 | 24/91 | 24/23 | unique_win | 2 | e004 |
| s3-e001 | 19/96 | 19/19 | tie_for_first | 4 | e007 |
| s3-e002 | 16/91 | 16/16 | tie_for_first | 3 | e003 |
| s3-e003 | 22/84 | 22/22 | tie_for_first | 2 | e007 |
| s3-e005 | 17/75 | 17/17 | tie_for_first | 2 | e007 |
| s4-e000 | 30/100 | 30/28 | unique_win | 5 | e006 |
| s4-e001 | 24/99 | 24/23 | unique_win | 6 | e005 |
| s4-e002 | 19/96 | 19/18 | unique_win | 4 | e006 |
| s4-e005 | 19/75 | 19/19 | tie_for_first | 2 | e006 |
| s5-e000 | 26/106 | 26/25 | unique_win | 6 | e006 |
| s5-e001 | 22/97 | 22/21 | unique_win | 4 | e005 |
| s5-e002 | 21/87 | 21/21 | tie_for_first | 3 | e003 |

## Distinguishing-cell audit

For queries where the ordinary cue is not a unique Jaccard win but the matched oracle is, the detailed rows compare ordinary and oracle recruitment of cells present in the target assembly but absent from the ordinary cue's strongest Jaccard distractor. See `per_query.jsonl` for complete candidate scores and cell IDs.
- s0-e001 vs e003 (assemblies 103/84): ordinary cue overlaps target/distractor 24/24; oracle 24/17; target-specific active cells ordinary 0/26, oracle 7/26.
- s0-e007 vs e005 (assemblies 79/77): ordinary cue overlaps target/distractor 18/18; oracle 18/11; target-specific active cells ordinary 0/21, oracle 7/21.
- s1-e002 vs e007 (assemblies 96/80): ordinary cue overlaps target/distractor 23/22; oracle 23/18; target-specific active cells ordinary 1/25, oracle 5/25.
- s1-e003 vs e007 (assemblies 88/80): ordinary cue overlaps target/distractor 25/24; oracle 25/19; target-specific active cells ordinary 1/20, oracle 6/20.
- s1-e006 vs e007 (assemblies 82/80): ordinary cue overlaps target/distractor 18/18; oracle 18/15; target-specific active cells ordinary 0/22, oracle 3/22.
- s2-e000 vs e003 (assemblies 95/80): ordinary cue overlaps target/distractor 23/22; oracle 23/13; target-specific active cells ordinary 1/26, oracle 10/26.
- s2-e001 vs e003 (assemblies 104/80): ordinary cue overlaps target/distractor 24/23; oracle 24/14; target-specific active cells ordinary 1/31, oracle 10/31.
- s2-e004 vs e007 (assemblies 80/76): ordinary cue overlaps target/distractor 20/20; oracle 20/15; target-specific active cells ordinary 0/16, oracle 5/16.
- s2-e006 vs e007 (assemblies 83/76): ordinary cue overlaps target/distractor 10/10; oracle 10/7; target-specific active cells ordinary 0/23, oracle 3/23.
- s3-e000 vs e004 (assemblies 91/86): ordinary cue overlaps target/distractor 24/23; oracle 24/17; target-specific active cells ordinary 1/19, oracle 7/19.
- s3-e001 vs e007 (assemblies 96/72): ordinary cue overlaps target/distractor 19/17; oracle 19/9; target-specific active cells ordinary 2/34, oracle 10/34.
- s3-e002 vs e003 (assemblies 91/84): ordinary cue overlaps target/distractor 16/16; oracle 16/12; target-specific active cells ordinary 0/22, oracle 4/22.
- s3-e003 vs e007 (assemblies 84/72): ordinary cue overlaps target/distractor 22/20; oracle 22/16; target-specific active cells ordinary 2/24, oracle 6/24.
- s3-e005 vs e007 (assemblies 75/72): ordinary cue overlaps target/distractor 17/17; oracle 17/12; target-specific active cells ordinary 0/24, oracle 5/24.
- s3-e006 vs e007 (assemblies 68/72): ordinary cue overlaps target/distractor 13/14; oracle 13/8; target-specific active cells ordinary 1/20, oracle 5/20.
- s4-e000 vs e006 (assemblies 100/68): ordinary cue overlaps target/distractor 30/25; oracle 30/17; target-specific active cells ordinary 5/39, oracle 13/39.
- s4-e001 vs e005 (assemblies 99/75): ordinary cue overlaps target/distractor 24/23; oracle 24/17; target-specific active cells ordinary 1/35, oracle 7/35.
- s4-e002 vs e006 (assemblies 96/68): ordinary cue overlaps target/distractor 19/16; oracle 19/13; target-specific active cells ordinary 3/38, oracle 6/38.
- s4-e005 vs e006 (assemblies 75/68): ordinary cue overlaps target/distractor 19/18; oracle 19/14; target-specific active cells ordinary 1/20, oracle 5/20.
- s5-e001 vs e005 (assemblies 97/70): ordinary cue overlaps target/distractor 22/19; oracle 22/16; target-specific active cells ordinary 3/39, oracle 6/39.
- s5-e002 vs e003 (assemblies 87/79): ordinary cue overlaps target/distractor 21/21; oracle 21/16; target-specific active cells ordinary 0/17, oracle 5/17.
- s5-e006 vs e007 (assemblies 71/76): ordinary cue overlaps target/distractor 15/16; oracle 15/10; target-specific active cells ordinary 0/14, oracle 5/14.
