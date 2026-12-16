# Current-source default-recurrent capacity attempt

- Status: stopped before the first 100-record checkpoint; no capacity metrics were produced.
- Command: `python tools/run_full_capacity_scaling.py --sizes 1000 --seeds 0,1,2 --sample-size 32 --preset baseline --corpus diverse_entities --ca3-capacity-only --output-root outputs/full_capacity_current_default_recurrent`
- Configuration: baseline 240-excitatory/60-inhibitory CA3, default recurrence scale 1.0, default DG bridge gain 180, online DG dictionary learning enabled, and CA1 relation probes disabled by capacity-only mode.
- Source digest recorded in the run manifest: `e5c8033d5276c21ea6be1617a59bc50ac13bb91b90ed2f0c56d15850aacc797a`.
- Runtime: the process remained CPU-active for more than 13 minutes without reaching 100 encoded records, so it was interrupted while processing the first 100-record block.
- The traceback and interruption log are in `outputs/capacity_current_default_recurrent_3seed.log`.

This attempt is not an evaluation result and must not be used to infer default-model capacity or retrieval quality. A completed default-recurrent run remains pending on stronger compute. The current-source zero-recurrence/frozen-DG ablation is a separate completed experiment with its own report and configuration.
