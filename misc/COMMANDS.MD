python run_experiments.py capacity --checkpoints 100 100000 --preset fast
python run_experiments.py ablation --seeds 0 1 2 3 4 5 6 7 8 9 --preset tuned
./run_kaggle_experiments.sh --override dg_bridge_lr=0.01




Run it later on Kaggle or a bigger machine
Use:
./run_kaggle_experiments.sh
Or directly:
python tools/large_scale_research_runner.py \
  --mode all \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --corpus-sizes 64 128 256 \
  --capacity-checkpoints 100 500 1000 \
  --capacity-preset fast \
  --capacity-sample-size 64 \
  --ablation-preset tuned \
  --public-dataset locomo \
  --public-eval-limit 0 \
  --output-root outputs/large_scale_runs

The public run uses LoCoMo turn-level evidence retrieval; it does not claim FB15k-237 link-prediction results.
