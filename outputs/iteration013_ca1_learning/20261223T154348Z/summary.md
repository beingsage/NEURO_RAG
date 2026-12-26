# Iteration 013 CA1 learning and retention

Run: `20261223T154348Z`
Seeds: `[0, 1, 2, 3, 4, 5]`; episodes per seed: `8`

| Representation / learner | Independent-query MSE (seed CI95) | Mean rank | Unique wins / queries |
|---|---:|---:|---:|
| `binary_support/batch_ridge` | 0.0649 [0.0610, 0.0687] | 1.33 | 36 / 48 |
| `binary_support/online_12_updates` | 0.1121 [0.1091, 0.1152] | 4.02 | 6 / 48 |
| `binary_support/online_1_update` | 0.1476 [0.1449, 0.1502] | 4.25 | 7 / 48 |
| `binary_support/online_bias_free` | 0.1738 [0.1728, 0.1747] | 3.75 | 9 / 48 |
| `binary_support/recursive_least_squares` | 0.0910 [0.0900, 0.0921] | 2.12 | 24 / 48 |
| `binary_support/static_associative` | 0.0681 [0.0445, 0.0916] | 1.85 | 31 / 48 |
| `normalized_rate/batch_ridge` | 0.0649 [0.0596, 0.0702] | 1.50 | 31 / 48 |
| `normalized_rate/online_12_updates` | 0.1119 [0.1078, 0.1160] | 3.98 | 6 / 48 |
| `normalized_rate/online_1_update` | 0.1470 [0.1451, 0.1490] | 4.25 | 7 / 48 |
| `normalized_rate/online_bias_free` | 0.1731 [0.1707, 0.1754] | 4.10 | 8 / 48 |
| `normalized_rate/recursive_least_squares` | 0.0873 [0.0838, 0.0907] | 1.75 | 28 / 48 |
| `normalized_rate/static_associative` | 0.0738 [0.0464, 0.1013] | 1.90 | 29 / 48 |
| `temporal_active_only/batch_ridge` | 0.0739 [0.0689, 0.0789] | 2.10 | 21 / 48 |
| `temporal_active_only/online_12_updates` | 0.1125 [0.1099, 0.1151] | 4.06 | 6 / 48 |
| `temporal_active_only/online_1_update` | 0.1471 [0.1449, 0.1494] | 4.02 | 8 / 48 |
| `temporal_active_only/online_bias_free` | 0.1740 [0.1726, 0.1753] | 4.29 | 7 / 48 |
| `temporal_active_only/recursive_least_squares` | 0.0935 [0.0922, 0.0948] | 2.75 | 18 / 48 |
| `temporal_active_only/static_associative` | 0.1053 [0.0605, 0.1502] | 2.60 | 23 / 48 |
| `temporal_features/batch_ridge` | 0.0839 [0.0801, 0.0878] | 1.77 | 25 / 48 |
| `temporal_features/online_12_updates` | 0.1249 [0.1213, 0.1286] | 4.50 | 6 / 48 |
| `temporal_features/online_1_update` | 0.1374 [0.1347, 0.1401] | 4.40 | 6 / 48 |
| `temporal_features/online_bias_free` | 0.1590 [0.1576, 0.1603] | 4.42 | 8 / 48 |
| `temporal_features/recursive_least_squares` | 0.0990 [0.0958, 0.1021] | 3.88 | 8 / 48 |
| `temporal_features/static_associative` | 0.1219 [0.0939, 0.1498] | 2.83 | 19 / 48 |

Per-seed retention matrices and representation diagnostics are in `seed_<n>.json`.
