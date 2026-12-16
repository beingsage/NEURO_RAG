# Synthetic CERA and Binding Multi-seed Diagnostic

- Run ID: `20261008T192129948565Z`
- Git revision: `10c03edc48423ff0c823a5a855795c2cd8015918`
- Seeds: `[42, 43, 44]`
- Status: `DIAGNOSTIC_ONLY`

Intervals bootstrap independent seed-level means. With few seeds they are unstable and are not query-level intervals.
This remains a synthetic mechanism diagnostic, not public benchmark or literature reproduction evidence.

| Metric | Mean | Seed-level bootstrap 95% interval | Seeds |
| --- | ---: | ---: | ---: |
| `binding/binding_delta/graph->sql` | -0.0262 | [-0.0422, -0.0027] | 3 |
| `binding/binding_delta/graph->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_delta/sql->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_delta/sql->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_delta/text->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_delta/text->sql` | -0.0544 | [-0.0663, -0.0422] | 3 |
| `binding/binding_index/graph->sql` | 0.9587 | [0.9334, 0.9954] | 3 |
| `binding/binding_index/graph->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_index/sql->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_index/sql->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_index/text->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/binding_index/text->sql` | 0.9145 | [0.8966, 0.9334] | 3 |
| `binding/correct_binding_score/graph->sql` | 0.5933 | [0.5816, 0.6071] | 3 |
| `binding/correct_binding_score/graph->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/correct_binding_score/sql->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/correct_binding_score/sql->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/correct_binding_score/text->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/correct_binding_score/text->sql` | 0.5817 | [0.5746, 0.5912] | 3 |
| `binding/shuffled_control_score/graph->sql` | 0.6195 | [0.5843, 0.6409] | 3 |
| `binding/shuffled_control_score/graph->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/shuffled_control_score/sql->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/shuffled_control_score/sql->text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/shuffled_control_score/text->graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `binding/shuffled_control_score/text->sql` | 0.6362 | [0.6333, 0.6409] | 3 |
| `cera/graph/sql` | 0.5933 | [0.5816, 0.6071] | 3 |
| `cera/graph/text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `cera/sql/graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `cera/sql/text` | 0.0000 | [0.0000, 0.0000] | 3 |
| `cera/text/graph` | 0.0000 | [0.0000, 0.0000] | 3 |
| `cera/text/sql` | 0.5817 | [0.5746, 0.5912] | 3 |

Machine-readable per-seed output: `summary.json`
