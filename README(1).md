# xPTB

This folder implements `xPTB`, a Topology-Constrained Patch-Time-Base network for computing power network traffic forecasting. The model targets traffic signals affected by per-channel capacity limits, node-conditional multi-scale workload patterns, and inter-node dependencies that combine physical topology with learned logical coupling.

## Core modules

1. `Capacity-Aware Forecasting Loss`
   - Adds an asymmetric overflow penalty when the prediction exceeds the estimated per-channel capacity.
   - Controlled by `--capacity_lambda`, `--capacity_quantile`, and `--no_capacity_loss`.

2. `MultiScaleDecomposition`
   - Splits the input into trend and seasonal streams with a learnable softmax mixture over moving-average kernels.
   - The default kernel bank is `13 25 49`.
   - Controlled by `--multiscale_kernels`, `--no_multiscale`, and `--kernel_size`.

3. `DualStreamTimeBaseEncoder`
   - Encodes trend and seasonal streams separately with patch embeddings and TimeBase mixer blocks.
   - Controlled by `--patch_len`, `--stride`, `--hidden_dim`, `--num_layers`, and `--linear_only`.

4. `TopologyConstrainedMixer`
   - Refines forecasts with a physical-topology sparsity mask and a learned adaptive residual graph.
   - Controlled by `--no_topo_mix`, `--topo_alpha`, `--no_adaptive_topo`, and `--no_sparse_graph`.

5. `Residual Forecasting Head`
   - Predicts future values on top of the last observed value for more stable long-horizon forecasting.
   - Controlled by `--no_residual_forecast`.

## Quick test

```bash
python newCode2/smoke_test.py
```

Expected output shape:

```text
Input: (2, 96, 8, 2)
Forecast: (2, 24, 8, 2)
Trend: (2, 96, 16)
Seasonal: (2, 96, 16)
```

## Train one dataset over all horizons

The default prediction horizons are `48 96 128 192 336 720`. For each horizon, `train.py` sets `seq_len = round(lookback_mult * pred_len)`, with `lookback_mult = 1.0` by default.

```bash
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
python -u newCode2/train.py --dataset ec --epochs 100 --patience 10 --batch_size 64
```

```bash
python -u newCode2/train.py --dataset isp --epochs 100 --patience 10 --batch_size 64
```

```bash
python -u newCode2/train.py --dataset abilene --epochs 100 --patience 10 --batch_size 64 --transform none --loss mse
```

```bash
python -u newCode2/train.py --dataset tmv2 --epochs 100 --patience 10 --batch_size 64 --transform none --loss mse
```

## Train all datasets

`--dataset all` runs EC, ISP, Abilene, TMV2, LBL, Electricity, ETTh1, and ETTh2 over all configured horizons.

```bash
python -u newCode2/train.py --dataset all --epochs 100 --patience 10 --batch_size 64 \
  2>&1 | tee newCode2/checkpoints/full_run.log
```

To reproduce only the four CPN traffic datasets used in the main comparison, run the four commands in the previous section separately.

## Innovation ablations

The following options disable individual xPTB innovations:

```bash
python -u newCode2/train.py --dataset ec --pred_lens 96 --no_capacity_loss
python -u newCode2/train.py --dataset ec --pred_lens 96 --no_multiscale
python -u newCode2/train.py --dataset ec --pred_lens 96 --no_adaptive_topo
python -u newCode2/train.py --dataset ec --pred_lens 96 --no_sparse_graph
```

You can also run the automated ablation driver:

```bash
python -u newCode2/ablation_innovations.py --datasets ec isp abilene tmv2 --pred_lens 48 96 192 336 720
```

## Important arguments

- `--dataset`: dataset name. Choices include `ec`, `isp`, `abilene`, `tmv2`, `lbl`, `electricity`, `etth1`, `etth2`, `ettm1`, `ettm2`, and `all`.
- `--pred_lens`: list of prediction horizons to sweep. Default is `48 96 128 192 336 720`.
- `--lookback_mult`: multiplier used to set `seq_len` from `pred_len`.
- `--hidden_dim`: hidden feature dimension.
- `--patch_len`: temporal patch length.
- `--stride`: patch stride. Default is `patch_len // 2`.
- `--num_layers`: number of TimeBase mixer layers.
- `--dropout`: dropout rate.
- `--linear_only`: uses only the per-channel linear dual-stream branch and skips the patch encoder.
- `--no_residual_forecast`: disables last-value residual forecasting.
- `--no_topo_mix`: disables the whole Topology-Constrained Channel Mixer.
- `--topo_alpha`: mixing strength of the Topology-Constrained Channel Mixer.
- `--no_adaptive_topo`: disables the learned adaptive adjacency inside TCCM.
- `--no_sparse_graph`: disables the topology-sparse mask inside TCCM.
- `--no_multiscale`: replaces multi-scale decomposition with a single moving-average kernel.
- `--multiscale_kernels`: moving-average kernel bank for multi-scale decomposition.
- `--no_capacity_loss`: disables Capacity-Aware Forecasting Loss.
- `--capacity_lambda`: weight of the capacity overflow penalty.
- `--capacity_quantile`: training-value quantile used as soft per-channel capacity.
- `--transform auto`: uses the dataset-specific default transform.
- `--loss auto`: uses the dataset-specific default training loss.
- `--max_pred_len`: skips horizons larger than the given value.
- `--skip_existing`: skips a run when its checkpoint already exists.

Checkpoints and `full_results.csv` are saved to `newCode2/checkpoints` by default.

