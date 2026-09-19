# D3 Scale0 Query Temporal Weights

## Source

- Experiment group: `output/exp_decoder_bridge_d0_d3_20260430_1531`
- Run: `D3_scale0_query_temporal_weights_seed2`
- Seed: `2`

## Architecture

This model keeps the TimeMixer context encoder and scale-0 decoder path, then lets the query branch adjust the temporal projection weights:

```text
context_hidden [B, 32, 64]
query_vec [B, 4, 64]

W(q) = W_TimeMixer + delta_W(query)
decoded_hidden = einsum(context_hidden, W(q))
prediction = Linear(64 -> 1)
prediction = TimeMixer window denorm(prediction)
```

The query-generated residual weight branch is zero-initialized, so training starts from the TimeMixer scale-0 decoder baseline and learns query-conditioned corrections.

## Metrics

- Best validation RMSE: `0.34737799707198697`
- Test RMSE: `3.2102343951456405`
- Test MAE: `1.7041320381126077`
- Best epoch: `19`

## Why Keep It

This is the strongest current architecture in the decoder bridge experiments. It outperforms the scale-0 TimeMixer decoder baseline by letting query information modulate the `32 -> 4` temporal mapping while preserving TimeMixer's forecasting bias.

## Included Files

- `config.yml`
- `model_config.json`
- `training_summary.json`
- `group_metrics_summary.csv`
- `training_history.csv`
- `best_model.pt`
- `loss_curves.png`
- `test_prediction_comparison.png`
