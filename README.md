# nsmd

Hydra-style MVP framework for nonstationary 2D scalar-field mode decomposition, coefficient learning, and single-condition inference.

Detailed design notes and the Cylinder Flow benchmark report are collected in [report.md](report.md).

The implementation intentionally avoids a large workflow engine. It uses a small set of independent modules:

```text
CSV dataset -> domain adapter -> mode preprocessing -> decomposer
           -> coefficient preprocessing -> regressor -> reconstruction/evaluation/report
```

The YAML layout is Hydra-compatible in spirit: presets compose dataset/domain/preprocess/decompose/model configs, and CLI overrides use `key=value`. The runner uses OmegaConf directly so the project can run in minimal environments; `hydra-core` can be added later without changing plugin code.

## Supported MVP features

### Domains

- rectangle
- disk
- arbitrary static mask from `.npy`

### Mode preprocessing

- mask application
- nearest missing-value fill
- train-mean subtraction
- optional temporal smoothing hook

### Decomposers

- POD/SVD
- masked POD
- weighted POD
- windowed POD
- exact DMD
- optimized DMD config name, currently lightweight exact-DMD fallback
- BOP-DMD config name, currently lightweight exact-DMD fallback
- windowed DMD
- mrDMD config name, currently lightweight windowed-DMD fallback
- DCT2
- FFT2
- Zernike disk basis

The fallback names are deliberate extension points: replace the registry factory with a PyDMD adapter or native implementation without changing the processes.

### Learning models

- Ridge
- ElasticNet
- Kernel Ridge
- Gaussian Process Regression
- Gradient Boosting style regressor
- SVR

All models share `fit(X, Y)` and `predict(X)`. Coefficients are learned from scalar condition columns plus time features.

## Data format

`conditions.csv`:

```csv
sample_id,field_csv,split,Re,alpha,beta
case_001,fields/case_001.csv,train,1000,0.0,1.5
```

field CSV:

```csv
x,y,t,f
0.0,0.0,0.0,1.23
```

`field_csv` paths are resolved relative to the condition CSV directory.

## Quick start

Generate the bundled demo data again, if needed:

```bash
python examples/make_demo_data.py
```

Validate the dataset:

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=validate \
  dataset.condition_csv=examples/data/conditions.csv \
  domain=rectangle
```

Run a decomposition comparison:

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=decomp_mvp \
  dataset.condition_csv=examples/data/conditions.csv \
  domain=rectangle \
  viz.make_animation=false
```

Run a small smoke decomposition:

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=decomp_mvp \
  dataset.condition_csv=examples/data/conditions.csv \
  domain=rectangle \
  domain.grid.nx=16 domain.grid.ny=16 \
  viz.make_animation=false \
  'cases=[{name: pod_svd, mode_preprocess: basic, decompose: pod_svd}]'
```

Compare learning models using one decomposition result:

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=train_mvp \
  upstream.decomp_run=runs/decomp_compare/latest \
  upstream.case=pod_svd \
  viz.make_animation=false
```

Single-condition inference:

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=infer_single \
  upstream.train_run=runs/train_compare/latest \
  upstream.model_case=best \
  query.condition_csv=examples/data/query_condition.csv \
  time.num=51
```

## Outputs

Each workflow creates a run directory:

```text
runs/<workflow>/<run_name>/
  configuration/resolved.yaml
  inputs/
  states/
  outputs/
  plots/
  comparison/
  *_report.html
```

Key files:

- `comparison/leaderboard.csv`: decomposition comparison summary
- `comparison/model_leaderboard.csv`: learning comparison summary
- `comparison/mode_count_vs_error_all.png`: mode-count accuracy comparison
- `cases/<case>/plots/*_panel.png`: original / reconstruction / error panel
- `outputs/pred_field.csv`: single-condition inferred field

## Extension pattern

Add a decomposer:

1. Implement a class under `src/nsmd/plugins/decomposers/`.
2. Register it with `@register_decomposer("method_name")`.
3. Add `configs/decompose/method_name.yaml`.
4. Add a smoke test.

Add a model:

1. Implement `fit(X, Y)` and `predict(X)` under `src/nsmd/plugins/models/`.
2. Register it with `@register_model("model_name")`.
3. Add `configs/model/model_name.yaml`.

The process files do not import concrete method classes directly; they use the registry.
