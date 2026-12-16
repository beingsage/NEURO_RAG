# ComplEx full-split attempt status

- Dataset: FB15k-237 official train/valid/test splits
- Requested run: seeds 0–4, full filtered test split, 20 epochs, dimension 100, 16 negatives, batch 1024, learning rate 0.001
- State: stopped before the first epoch completed; no benchmark result or metrics artifact was produced
- Reason: CPU-bound training had not emitted an epoch summary after more than two minutes on this machine
- Interpretation: this is not a result and must not be compared with DistMult
- Existing validated multi-seed KG evidence remains the five-seed DistMult run linked from `outputs/public_benchmarks/FB15K237_LATEST.txt`
