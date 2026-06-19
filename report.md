---
title: "nsmd 非定常2次元場モード分解・係数学習基盤 利用／設計レポート"
lang: ja-JP
date: 2026-06-18
version: "対象コード 0.1.0"
---

# nsmd 非定常2次元場モード分解・係数学習基盤 利用／設計レポート

## 0. この文書について

本書は、`nsmd` リポジトリのソースコード、設定ファイル、サンプルデータ、テストを読み、実装されている処理を基準としてまとめた利用・設計レポートである。対象パッケージのバージョンは `pyproject.toml` に記載された **0.1.0** である。

本書の主な対象読者は次の3者である。

| 読者 | 本書から把握できること |
|---|---|
| データ取得・装置開発担当者 | どのようなCSVを用意し、どの結果を見て計測・装置・解析条件を判断するか |
| 解析担当者 | POD、DMD、DCT、FFT、Zernike、係数回帰の意味、適用条件、評価方法 |
| 運用・開発担当者 | モジュール構成、処理の依存関係、設定切替、モデル・手法の追加箇所、現状の制約 |

> [!IMPORTANT]
> 本書では、「理論上の手法」と「本リポジトリで現在実装されている処理」を区別する。特に `dmd_optimized`、`bop_dmd`、`mrdmd` は、設定名は存在するが、現在は完全な各アルゴリズムではなくMVP用の代替実装である。

### Markdown、Mermaid、数式の表示

本ファイルは UTF-8 で作成している。図は標準の fenced Mermaid、数式は `$...$` と `$$...$$` を使用している。

- GitHub、GitLab、Mermaid対応Markdownプレビューでは、そのまま図を表示できる。
- GitHubの数式表示、MathJax、KaTeXに対応するビューアーで数式を表示できる。
- 単独HTMLへ変換する場合は、MermaidとMathJaxを処理できるQuarto、またはPandocとMermaid filterを使用する。

例：

```bash
# 数式をMathJaxで表示する基本変換
pandoc レポート.md -s --mathjax -o レポート.html

# MermaidもHTML中のSVGへ変換する場合は、Mermaid対応filterを併用する
# 例: mermaid-filterを導入済みの環境
pandoc レポート.md -s --mathjax --filter mermaid-filter -o レポート.html
```

---

# 1. エグゼクティブサマリ

## 1.1 本コードの目的

`nsmd` は、複数の実験条件または装置条件で取得した、時間変化する2次元スカラー場

$$
f(x,y,t;\boldsymbol{\mu})
$$

を対象として、次の一連の作業を実行するための軽量基盤である。

1. 条件テーブルと時空間分布CSVを読み込む。
2. 矩形、円形、任意マスクの解析領域へデータを格子化する。
3. 欠損補完、マスク適用、平均場除去などを行う。
4. POD、DMD、DCT、FFT、Zernikeなどで低次元係数へ分解する。
5. 複数の分解法について、モード数と再構成精度を比較する。
6. 条件値と時刻からモード係数を予測する回帰モデルを学習する。
7. 未知の単一条件について、係数と時空間分布を推論する。

ここで $\boldsymbol{\mu}$ は、Reynolds数、温度、圧力、角度、流量、装置設定値など、条件CSVの各数値列から構成されるベクトルである。

## 1.2 本コードが支援する判断

| 判断 | 主に使用するワークフロー | 見るべき結果 |
|---|---|---|
| 入力データが解析可能か | `validate_dataset` | `data_quality.csv`、`domain_preview.png` |
| 少ないモードで場を表現できる手法はどれか | `decomp_compare` | `mode_count_vs_error_all.png`、`leaderboard.csv` |
| 過渡部や境界付近で破綻しない手法はどれか | `decomp_compare` | `metrics_by_time_all.csv`、境界誤差、アニメーション |
| 条件から分布を推論する学習モデルはどれが良いか | `train_compare` | `model_leaderboard.csv`、係数誤差、field誤差 |
| 選択したモデルで新条件を推論したい | `infer_single` | `pred_field.csv`、`pred_field.npz`、`pred_animation.gif` |

## 1.3 コード全体の最短理解

```mermaid
flowchart LR
    A["条件CSV"] --> C["CSVデータセット読込"]
    B["各条件に対応する x,y,t,f CSV"] --> C
    D["ドメイン設定<br/>矩形・円形・任意マスク"] --> C
    C --> E["モード分解前処理"]
    E --> F["POD・DMD・固定基底分解"]
    F --> G["モード係数"]
    G --> H["学習前処理<br/>選択・複素数展開・標準化"]
    I["条件値と時刻"] --> H
    H --> J["回帰モデル"]
    J --> K["予測係数"]
    K --> L["逆変換"]
    L --> M["予測時空間分布"]
    F --> N["分解比較・可視化"]
    M --> O["学習比較・単一条件推論"]
```

## 1.4 現行実装で特に注意すべき点

| 項目 | 現状 | 利用時の意味 |
|---|---|---|
| Hydra | `hydra-core` は依存に含まれるが、実行部は `OmegaConf` と独自CLI解析 | `--multirun` や標準Hydra Defaults Listをそのまま使う実装ではない |
| `dmd_optimized` | Exact DMDの代替実装 | Optimized DMD固有のvariable projectionは未実装 |
| `bop_dmd` | Exact DMDの代替実装 | bagging、アンサンブル、不確実性評価は未実装 |
| `mrdmd` | Windowed DMDの簡易代替 | 階層的なmulti-resolution DMDではない |
| `weighted_pod` | 重み付き式を実装しているが、現在の `area` 重みも全て1 | 現行標準設定では通常PODと同等になりやすい |
| `masked_pod` | 有効マスク点だけを使うPOD | 通常の `pod_svd` も内部では有効マスクだけをflattenするため、現在は実質的に近い |
| Windowed POD/DMDの学習利用 | 分解比較時は窓ごとに再構成するが、学習後の逆変換は最初の窓の基底を使用 | 現行版では `windowed_pod` / `windowed_dmd` を `train_compare` の上流に選ばないことを推奨 |
| 時間リサンプリング | 設定名はあるが処理は未実装 | サンプル間で時刻列と時刻数を揃えて入力することが望ましい |
| 境界拡張 | 設定上のhookのみで実処理なし | FFT/DCTの境界条件はユーザーがデータ準備で担保する |

---

# 2. 解析対象と数理的な全体像

## 2.1 入力される時空間場

サンプル $s$ ごとに条件ベクトル

$$
\boldsymbol{\mu}_s = [\mu_{s,1},\mu_{s,2},\ldots,\mu_{s,p}]^\mathsf{T}
$$

と、時刻列

$$
\boldsymbol{t}_s = [t_{s,1},t_{s,2},\ldots,t_{s,T_s}]
$$

および2次元場

$$
f_s(x,y,t_{s,j})
$$

を与える。

格子化後、ドメイン内の有効点数を $N_v$ とすると、各時刻の場はベクトル

$$
\boldsymbol{x}_{s,j}\in\mathbb{R}^{N_v}
$$

へ変換され、スナップショット行列は

$$
X_s=
\begin{bmatrix}
\boldsymbol{x}_{s,1} & \boldsymbol{x}_{s,2} & \cdots & \boldsymbol{x}_{s,T_s}
\end{bmatrix}
\in\mathbb{R}^{N_v\times T_s}
$$

となる。

## 2.2 モード分解の役割

多くの分解手法では、前処理後の場を次のように近似する。

$$
\tilde{\boldsymbol{x}}_s(t)
\approx
\sum_{k=1}^{K} a_{s,k}(t)\boldsymbol{\phi}_k
=
\Phi\boldsymbol{a}_s(t)
$$

- $\boldsymbol{\phi}_k$：空間モードまたは固定基底
- $a_{s,k}(t)$：時刻ごとのモード係数
- $K$：保持するモード数
- $\Phi=[\boldsymbol{\phi}_1,\ldots,\boldsymbol{\phi}_K]$

本コードでは、元の高次元場を直接学習するのではなく、低次元係数を学習する。

$$
\hat{\boldsymbol{a}}(t;\boldsymbol{\mu})
=
g_\theta\!\left(\boldsymbol{\mu},\psi(t)\right)
$$

ここで、標準設定の時間特徴は

$$
\psi(t)=
\begin{bmatrix}
t & t^2 & \sin(2\pi t) & \cos(2\pi t)
\end{bmatrix}^{\mathsf T}
$$

である。推論された係数を分解器の逆変換へ戻し、

$$
\hat{\boldsymbol{x}}(t;\boldsymbol{\mu})
=\Phi\hat{\boldsymbol{a}}(t;\boldsymbol{\mu})+\bar{\boldsymbol{x}}_{\mathrm{train}}
$$

として時空間分布を生成する。

## 2.3 本方式が適している問題

- 高解像度2次元分布が、比較的少数の空間パターンで表現できる。
- 条件値の変化に対して、モード係数がある程度滑らかに変化する。
- 時間変化を、条件と時刻から係数回帰する形式で扱える。
- 過渡現象、振動、準定常状態を、再構成誤差や係数変化として比較したい。
- 直接の深層学習より、モードと係数を通した可視性・説明性を重視する。

## 2.4 本方式だけでは不十分になりやすい問題

- サンプル間で空間構造が大きく移動・変形し、共通基底が成立しない。
- 予測対象条件が学習条件範囲から大きく外れる。
- 時間発展が履歴依存で、同じ $(\boldsymbol{\mu},t)$ に複数の状態が対応する。
- ドメイン形状や格子そのものがサンプルごとに変わる。
- 衝撃波、移動界面などにより、非常に多数の線形モードが必要になる。
- 欠測が大きく、最近傍補完では構造を保てない。

---

# 3. リポジトリ全体の構成

## 3.1 ディレクトリ構成

```text
nsmd_project/
├── README.md
├── pyproject.toml
├── configs/
│   ├── config.yaml
│   ├── preset/
│   ├── dataset/
│   ├── domain/
│   ├── mode_preprocess/
│   ├── decompose/
│   ├── train_preprocess/
│   ├── model/
│   ├── eval/
│   └── viz/
├── examples/
│   ├── make_demo_data.py
│   └── data/
├── src/nsmd/
│   ├── run.py
│   ├── core/
│   ├── data/
│   ├── domain/
│   ├── preprocess/
│   ├── pipeline/
│   ├── plugins/
│   │   ├── decomposers/
│   │   ├── train_preprocess/
│   │   ├── models/
│   │   ├── metrics/
│   │   └── viz/
│   └── processes/
└── tests/
    └── test_smoke.py
```

## 3.2 モジュール責務

| モジュール | 主なファイル | 責務 |
|---|---|---|
| 実行入口 | `src/nsmd/run.py` | 設定読込、runディレクトリ作成、ワークフロー選択 |
| 設定 | `core/config.py` | preset読込、config group展開、`key=value` override |
| 共通型 | `core/types.py` | `DomainSpec`、`SequenceSample`、`SequenceDataset`、`DecompResult` |
| レジストリ | `core/registry.py` | 分解器、学習前処理、モデルの名前解決 |
| artifact | `core/artifact.py` | YAML、JSON、CSV、joblib保存、`latest`リンク |
| 配列変換 | `core/array.py` | mask内flatten、unflatten、重みベクトル |
| データ読込 | `data/csv_dataset.py` | 条件CSV、field CSV、空間補間、品質情報生成 |
| ドメイン | `domain/spec.py` | 矩形、円形、任意マスクの格子・mask生成 |
| モード前処理 | `preprocess/pipeline.py` | mask、欠損補完、平均除去、平滑化 |
| 分解器 | `plugins/decomposers/` | POD、DMD、DCT、FFT、Zernike |
| 学習前処理 | `plugins/train_preprocess/` | 時間特徴、係数選択、複素数展開、標準化 |
| 回帰モデル | `plugins/models/` | scikit-learn回帰器の共通ラッパー |
| 評価 | `plugins/metrics/` | field誤差、係数誤差、時間別・境界別誤差 |
| 可視化 | `plugins/viz/` | domain図、比較パネル、GIF、グラフ、HTML |
| ワークフロー | `processes/` | validate、分解比較、学習比較、推論の組み立て |

## 3.3 依存関係

```mermaid
flowchart TD
    RUN["run.py"] --> CFG["core.config"]
    RUN --> PROC["processes"]
    PROC --> DATA["data"]
    PROC --> DOMAIN["domain"]
    PROC --> PRE["preprocess"]
    PROC --> REG["core.registry"]
    REG --> DECOMP["plugins.decomposers"]
    REG --> TP["plugins.train_preprocess"]
    REG --> MODEL["plugins.models"]
    PROC --> METRIC["plugins.metrics"]
    PROC --> VIZ["plugins.viz"]
    DATA --> TYPES["core.types"]
    DOMAIN --> TYPES
    PRE --> TYPES
    DECOMP --> TYPES
    METRIC --> TYPES
    PROC --> ART["core.artifact"]
```

設計上の重要点は、`processes` が具体的なPODクラスやRidgeクラスを直接選ばず、レジストリを介して設定名から生成することである。これにより、新しい手法を追加しても、比較ワークフロー本体を変更せずに済む。

---

# 4. 必要な入力データ

## 4.1 条件テーブル `conditions.csv`

各行が1つの実験、計算、装置条件に対応する。

```csv
sample_id,field_csv,split,Re,alpha,beta
case_001,fields/case_001.csv,train,800,0.0,1.0
case_002,fields/case_002.csv,train,1000,0.2,1.1
case_003,fields/case_003.csv,val,1400,0.6,1.3
case_004,fields/case_004.csv,test,1600,0.8,1.4
```

### 必須・推奨列

| 列 | 必須性 | 型 | 内容 |
|---|---:|---|---|
| `sample_id` | 必須 | 文字列 | 一意なサンプル識別子 |
| `field_csv` | 必須 | 文字列 | 対応する時空間分布CSVへのパス |
| `split` | 推奨 | `train` / `val` / `test` | 学習・検証・テストの分割 |
| 条件列 | 必須 | 数値 | 例：`Re`、`alpha`、`beta`、温度、圧力、角度など |
| `domain_id` | 任意 | 文字列 | ドメイン識別用。現行コードでは学習条件から除外される |
| `device_id` | 任意 | 文字列 | 装置識別用。現行コードでは学習条件から除外される |
| `case_tag` | 任意 | 文字列 | 状態区分用。現行コードでは学習条件から除外される |

### 条件列の自動判定

`dataset.condition_cols: null` の場合、次を除く **数値列** が自動的に条件変数として採用される。

```text
sample_id, field_csv, split, domain_id, device_id, case_tag
```

意図しない数値列、例えば連番、測定回数、品質フラグがあると学習入力へ混入する。実データでは明示指定を推奨する。

```yaml
dataset:
  condition_cols: [Re, alpha, beta]
```

### パス解決

`field_csv` の相対パスは、`conditions.csv` が存在するディレクトリを基準に解決される。

```text
data/conditions.csv
  field_csv = fields/case_001.csv

実際の参照先 = data/fields/case_001.csv
```

## 4.2 各サンプルの時空間分布CSV

標準形式は次である。

```csv
x,y,t,f
0.000,0.000,0.000,0.120
0.032,0.000,0.000,0.126
0.064,0.000,0.000,0.131
0.000,0.000,0.050,0.118
```

| 列 | 必須 | 内容 |
|---|---:|---|
| `x` | 必須 | 空間$x$座標 |
| `y` | 必須 | 空間$y$座標 |
| `t` | 必須 | 時刻 |
| `f` | 必須 | スカラー場の値 |

列名は `configs/dataset/csv_tables.yaml` で変更できる。

```yaml
field_schema:
  x_col: x
  y_col: y
  t_col: t
  value_col: f
```

### 現行コードが想定すること

- 1ファイルに全時刻の点データが縦持ちで入る。
- 同一時刻の各点は、構造格子でも散在点でもよい。
- 各時刻の点群を、共通の解析格子へ線形補間する。
- 線形補間で値が得られない点は最近傍補間する。
- ドメイン外は `NaN` とする。
- 時刻はCSV中の一意値を昇順に使用する。

### 実用上の推奨

| 項目 | 推奨 |
|---|---|
| 単位 | 全サンプルで統一し、READMEまたは別のデータ辞書に明記する |
| 時刻数 | Windowed法を使う場合、全サンプルで同一の時刻数にする |
| 時刻位置 | DMDを使う場合、等間隔で揃える。現行Exact DMDは実際の$\Delta t$を使わない |
| 座標範囲 | domainの `bounds` と一致させる |
| 欠測 | 欠測理由を別列・別ファイルで管理し、補完前の生データを保存する |
| 複数物理量 | 現行版は単一列 `f` のみ。`u,v` などのベクトル場は未対応 |

## 4.3 単一条件推論CSV

推論時は学習に使った条件列を1行で与える。

```csv
Re,alpha,beta
1300,0.5,1.25
```

- 行数は厳密に1行でなければならない。
- 学習時に使った条件列が全て必要である。
- 余分な列は使用されない。
- 条件が学習範囲外でも現行コードは警告しない。

## 4.4 入力から内部配列への変換

```mermaid
flowchart TD
    A["field CSVの点データ"] --> B["時刻ごとに分割"]
    B --> C["線形griddata"]
    C --> D{"未補間点があるか"}
    D -->|はい| E["最近傍griddataで補完"]
    D -->|いいえ| F["解析格子"]
    E --> F
    F --> G["domain mask適用"]
    G --> H["field: T × ny × nx"]
    H --> I["有効点のみflatten"]
    I --> J["snapshot matrix: n_valid × T"]
```

---

# 5. ドメインと境界領域

## 5.1 矩形ドメイン

設定例：

```yaml
name: rectangle
bounds:
  x_min: 0.0
  x_max: 1.0
  y_min: 0.0
  y_max: 1.0
grid:
  nx: 32
  ny: 32
mask:
  type: full
weights:
  type: uniform
```

- 全格子点が有効である。
- POD、DMD、DCT、FFTを利用できる。
- `boundary.x`、`boundary.y` は設定に存在するが、現行前処理では境界拡張処理に使用されない。

## 5.2 円形ドメイン

```yaml
name: disk
center:
  x: 0.0
  y: 0.0
radius: 1.0
bounds:
  x_min: -1.0
  x_max: 1.0
  y_min: -1.0
  y_max: 1.0
grid:
  nx: 64
  ny: 64
mask:
  type: disk
weights:
  type: area
```

- 矩形格子上に円形maskを生成する。
- POD、DMD、Zernikeを利用できる。
- Zernikeは円形領域向けの固定基底である。
- 現在の `area` 重みは実装上全て1であり、極座標の面積要素 $r\,dr\,d\theta$ や格子セル面積を反映していない。

## 5.3 任意マスク

```yaml
name: arbitrary_mask
bounds:
  x_min: 0.0
  x_max: 1.0
  y_min: 0.0
  y_max: 1.0
grid:
  nx: 64
  ny: 64
mask:
  type: file
  path: examples/data/mask.npy
  valid_value: 1
weights:
  type: area
```

- `.npy` 配列から有効領域を作る。
- maskサイズが設定格子と異なる場合は、最近傍インデックスによる簡易リサイズを行う。
- maskパスは現在の作業ディレクトリを基準に解決される。
- POD、DMDは有効点だけをベクトル化して処理する。

## 5.4 重み付き内積

理論上、非一様格子や面積要素を考慮する場合は

$$
\langle \boldsymbol{u},\boldsymbol{v}\rangle_W
=
\boldsymbol{u}^{\mathsf T}W\boldsymbol{v}
$$

を使う。$W$ は各有効点の面積・求積重みを対角成分に持つ行列である。

現行コードの `weighted_pod` はこの形式に対応する計算構造を持つが、標準domainで生成される重みは全て1である。そのため、非一様格子で本当に面積重みを使うには、`build_domain()` の拡張が必要である。

---

# 6. モード分解前処理

## 6.1 現在の標準前処理

`basic`、`rectangle_basic`、`disk_basic`、`arbitrary_mask_basic` は、現在はいずれも実質的に同じ処理である。

```yaml
steps:
  - name: apply_mask
  - name: fill_missing
    method: nearest
  - name: subtract
    mode: train_mean_field
```

## 6.2 処理順序

```mermaid
flowchart LR
    A["格子化済みfield"] --> B["mask外をNaN"]
    B --> C["mask内NaNを最近傍補完"]
    C --> D["train平均場を減算"]
    D --> E["必要なら時間平滑化"]
    E --> F["モード分解入力"]
```

## 6.3 `train_mean_field`

学習サンプルごとに時間平均場を計算し、それをサンプル間で平均する。

$$
\bar f_{\mathrm{train}}(x,y)
=
\frac{1}{N_{\mathrm{train}}}
\sum_{s\in\mathrm{train}}
\left(
\frac{1}{T_s}\sum_{j=1}^{T_s}f_s(x,y,t_{s,j})
\right)
$$

分解対象は

$$
\tilde f_s(x,y,t)=f_s(x,y,t)-\bar f_{\mathrm{train}}(x,y)
$$

となる。再構成時には平均場を足し戻す。

### メリット

- 大きな定常平均成分を除き、変動構造へモードを割り当てやすい。
- 未知条件推論時にも、学習データから得た共通平均場を足し戻せる。

### 注意点

- 条件ごとに平均場が大きく変わる場合、共通平均場だけでは高いrankが必要になる。
- 平均場そのものを条件から学習する仕組みはない。

## 6.4 他の減算モード

コード上は次も利用できる。

| mode | 処理 | 推論適性 |
|---|---|---|
| `train_mean_field` | 学習全体の共通平均場を減算 | 単一未知条件推論に利用可能 |
| `temporal_mean` | 各サンプル自身の時間平均を減算 | 未知サンプルでは真の時間平均が必要になるため推論に不向き |
| `initial` | 各サンプルの初期場を減算 | 未知条件の初期場が別途必要 |
| `none` | 減算なし | 平均成分もモードで表現する |

`infer_single` が自動的に足し戻すのは、前処理stateに保存された `train_mean_field` だけである。

## 6.5 欠損補完

`fill_missing` は、格子インデックス上のユークリッド距離で最も近い有限値を使用する。これは単純で安定だが、次の性質を持つ。

- 穴が小さい場合には有効。
- 大きな欠測領域では不自然な平坦構造を作りやすい。
- 物理境界をまたぐ最近傍値を使う可能性がある。
- 補完の不確実性は評価しない。

## 6.6 時間平滑化

`temporal_smooth` を追加すると、各画素の時間系列にSavitzky–Golay filterを適用する。

```yaml
- name: temporal_smooth
  method: savgol
  window: 5
  polyorder: 2
```

ノイズ低減には有効だが、短い過渡ピークや高周波振動を弱める可能性がある。元データと平滑化後の比較を必ず行うべきである。

## 6.7 現在hookだけ存在する処理

次のstep名は認識されるが、現行MVPでは処理を行わずスキップされる。

```text
grid_interpolate
 time_resample
 boundary_extend
```

空間補間は既にCSV loader内で実行される。時間リサンプリングと境界拡張は未実装である。

---

# 7. モード分解手法

## 7.1 共通インターフェース

全分解器は概ね次を提供する。

| メソッド | 役割 |
|---|---|
| `fit(dataset, domain)` | 学習splitから基底・モードを構築する |
| `transform(sample)` | 時空間場を係数へ変換し再構成する |
| `inverse_transform(coeff, ...)` | 係数から場へ戻す |
| `rank_sweep(sample, k_list)` | 保持モード数ごとの再構成を返す |
| `coeff_meta()` | 係数次元、複素数表現などを返す |
| `mode_meta()` | 固有値、特異値、基底indexなどを返す |

## 7.2 POD / SVD

### 理論

前処理後スナップショットを連結した行列を

$$
X=
\begin{bmatrix}
X_1 & X_2 & \cdots & X_{N_{\mathrm{train}}}
\end{bmatrix}
$$

とし、特異値分解する。

$$
X=U\Sigma V^{\mathsf T}
$$

上位 $K$ 列を使い、

$$
\Phi_K=U_{:,1:K},\qquad
A_K=\Phi_K^{\mathsf T}X
$$

とする。PODは、同じモード数の線形直交基底の中で、学習スナップショットの二乗再構成誤差を最小にする。

### コード上の実装

- `PodSvdDecomposer`
- 全trainサンプルの時刻スナップショットを列方向に連結する。
- SVDは `numpy.linalg.svd` を使用する。
- 特異値は `mode_meta.json` へ保存する。
- 係数はモードへの直交射影で求める。

### 使いどころ

- 場が少数の支配的な空間パターンで表現できる。
- モード数と再構成誤差の基準線が必要。
- 周波数より、圧縮率と空間構造を重視する。
- 過渡現象を含むが、全期間を共通基底で表現できる。

### メリット

- 再構成効率が高い。
- モードが直交し、係数解釈が比較的安定する。
- 学習モデルへ渡す係数として扱いやすい。

### 注意点

- 時間周波数、成長率、減衰率を直接与えない。
- 移動する局所構造では多数モードを要する場合がある。
- 全条件を一つの共通PODへまとめるため、条件ごとの構造差が大きいと効率が落ちる。

## 7.3 Masked POD

任意ドメインの有効点だけを用いてPODする意図の手法である。

現行コードでは、`flatten_field()` が全分解器に対して常に `domain.mask` 内だけを抽出する。そのため、`pod_svd` も任意maskを考慮する。`masked_pod` は設定名として明確さを与えるが、現時点のアルゴリズム差はほぼない。

## 7.4 Weighted POD

### 理論

$$
X_W=W^{1/2}X
$$

に対してSVDを行う。

$$
X_W=U_W\Sigma V^{\mathsf T}
$$

係数と再構成は

$$
A=U_W^{\mathsf T}W^{1/2}X
$$

$$
\hat X=W^{-1/2}U_WA
$$

である。

### 現行実装の注意

`weights.type: area` でも、現在生成される重みは有効点で全て1である。したがって、標準設定の `weighted_pod` は通常PODと同じ結果になりやすい。

## 7.5 Windowed POD

### 考え方

全時刻に1つの基底を当てる代わりに、時間窓 $[t_a,t_b]$ ごとにPOD基底を求める。

$$
X^{(w)}\approx\Phi^{(w)}A^{(w)}
$$

重複窓では、再構成値と係数を単純平均する。

### 使いどころ

- 初期過渡と準定常で空間構造が変わる。
- 長時間で支配モードがドリフトする。
- 全期間PODでは必要モード数が多い。

### 現行実装上の重要制約

窓ごとに基底が異なるにもかかわらず、重複窓の同じ列番号の係数を平均している。列番号が窓間で同じ物理モードを表す保証はない。また `train_compare` や `infer_single` で係数から逆変換する際は、最初の窓のPOD基底だけを使う。

したがって、現行版では次を推奨する。

- `decomp_compare` で局所再構成を比較する用途：利用可能。
- `train_compare` の上流分解として使用：非推奨。

## 7.6 Exact DMD

### 理論

連続するスナップショットを

$$
X=
\begin{bmatrix}
\boldsymbol{x}_1 & \boldsymbol{x}_2 & \cdots & \boldsymbol{x}_{m-1}
\end{bmatrix}
$$

$$
Y=
\begin{bmatrix}
\boldsymbol{x}_2 & \boldsymbol{x}_3 & \cdots & \boldsymbol{x}_{m}
\end{bmatrix}
$$

として、

$$
Y\approx AX
$$

を満たす低次元線形作用素を求める。$X=U\Sigma V^*$ とすると、縮約作用素は

$$
\tilde A=U_r^*YV_r\Sigma_r^{-1}
$$

である。

$$
\tilde A W=W\Lambda
$$

を解き、DMDモードを

$$
\Phi=YV_r\Sigma_r^{-1}W
$$

とする。

### コード上の実装

- 各trainサンプル内の隣接時刻ペアを連結する。
- サンプル末尾と別サンプル先頭は接続しない。
- DMD固有値を `mode_meta.json` に保存する。
- 各時刻の係数は、

$$
\boldsymbol{a}(t)=\arg\min_{\boldsymbol{a}}
\left\|\Phi\boldsymbol{a}-\boldsymbol{x}(t)\right\|_2
$$

として独立に最小二乗で求める。

### 実装の性格

標準的なDMD予測では、初期振幅 $\boldsymbol{b}$ と固有値を用い、

$$
\boldsymbol{x}(t_j)\approx\Phi\Lambda^j\boldsymbol{b}
$$

のような指数時間発展を使う。本コードはこの時間発展を推論に使わず、DMDモード上の時刻別係数を別の回帰モデルで学習する。

したがって、このコードにおけるDMDは主に

- 動的特徴を反映した複素空間基底の生成
- 固有値の診断情報
- 係数回帰用の低次元表現

として機能する。DMD単体の将来予測器ではない。

### 注意点

- 実際の時刻間隔 $\Delta t$ はDMD fittingで使用されない。
- 不等間隔時刻には理論上適切でない。
- 固有値やモードの順序は `numpy.linalg.eig` の返却順であり、エネルギー順ではない。
- rank sweepで先頭$K$モードを取っても、誤差が単調に減る保証はない。

## 7.7 Windowed DMD

時間窓ごとにExact DMDをfitし、重複区間で再構成と係数を平均する。

### 利点

- 過渡区間と準定常区間で異なる局所DMDを得られる。
- 全期間1つの線形作用素では表しにくい変化に対応しやすい。

### 制約

Windowed PODと同様に、窓間のモード対応付けは行わない。学習後逆変換では最初の窓モデルだけを使用するため、現行版での学習上流利用は非推奨である。

## 7.8 `dmd_optimized`、`bop_dmd`、`mrdmd`

| 設定名 | 理論上の手法 | 現在の実装 |
|---|---|---|
| `dmd_optimized` | 不等間隔時刻にも対応可能なvariable projection型Optimized DMD [R5] | `DmdExactDecomposer` を使用し、noteだけ付加 |
| `bop_dmd` | Optimized DMDのbagging ensembleと不確実性評価 [R6] | `DmdExactDecomposer` を使用し、`n_trials` 等は未使用 |
| `mrdmd` | 時間領域を階層分割するmulti-resolution DMD [R7] | `WindowedDmdDecomposer` の簡易代替 |

比較表にこれらを含める場合、現時点では独立した手法比較にならないことに注意する。

## 7.9 DCT2

### 理論

2次元DCTは、場を余弦基底で表現する。

概念的には

$$
f(x_i,y_j)
\approx
\sum_{p=0}^{P-1}\sum_{q=0}^{Q-1}
C_{p,q}
\cos\!\left(\frac{\pi(2i+1)p}{2N_x}\right)
\cos\!\left(\frac{\pi(2j+1)q}{2N_y}\right)
$$

である。

### 実装

- `scipy.fft.dctn(..., norm="ortho")` を使う。
- 低空間周波数から順に、$i_y^2+i_x^2$ の小さい係数を選ぶ。
- データから基底を学習せず、固定基底である。

### 使いどころ

- 矩形領域。
- 境界付近で滑らか、または鏡映的に延長可能な場。
- 低周波で滑らかな分布。
- PODとの比較用の単純で高速な基準線。

### 注意点

- 現行コードは設定された境界条件を検査しない。
- 不連続な境界や局所構造ではringingや低い圧縮効率が生じる。

## 7.10 FFT2

### 理論

$$
f(x,y)=
\sum_{k_x}\sum_{k_y}
\hat f_{k_x,k_y}
\exp\!\left(i(k_xx+k_yy)\right)
$$

として複素フーリエ係数へ展開する。

### 使いどころ

- 矩形領域。
- 周期境界が自然な問題。
- 進行波、周期パターン、空間周波数解析。

### 現行実装の注意

- 周期境界をコードで検査しない。
- 低周波indexを順番に選ぶが、実数場に必要な複素共役ペアを必ず同時選択する保証がない。
- 逆変換後に実部だけを使用するため、共役ペアが欠けたrankでは振幅が歪む場合がある。

FFT2のrank sweepは、必ず静止画・アニメーションと併せて判断するべきである。

## 7.11 Zernike

### 理論

単位円盤上のZernike基底は、径方向多項式と角度方向関数から構成される。

$$
Z_n^m(r,\theta)=R_n^m(r)\cos(m\theta)
$$

または

$$
Z_n^{-m}(r,\theta)=R_n^m(r)\sin(m\theta)
$$

径方向多項式は

$$
R_n^m(r)=
\sum_{j=0}^{(n-m)/2}
(-1)^j
\frac{(n-j)!}
{j!\left(\frac{n+m}{2}-j\right)!\left(\frac{n-m}{2}-j\right)!}
 r^{n-2j}
$$

である。ただし $n-m$ は偶数である。

### コード上の実装

- 円形mask内の座標を、valid点の平均中心と最大半径で正規化する。
- cos系、sin系の基底候補を生成する。
- 実際の離散格子上でQR分解し、数値的に直交化する。
- 係数は直交基底への射影で求める。

### 使いどころ

- 円形センサー、円形観測窓、光学開口、円筒断面。
- 円盤上で滑らかな低次構造。
- 回転・放射・方位方向の形状を係数として見たい。

### 注意点

- QR後の基底は、標準的な正規化Zernikeそのものとは一致しない場合がある。
- maskが完全な円盤から大きく欠けると、Zernikeの物理的解釈は弱くなる。

## 7.12 手法選択表

| 目的・データ特性 | 第一候補 | 比較候補 | コメント |
|---|---|---|---|
| 全体を少数モードで圧縮 | POD | DCT、Zernike | まずPODを基準線にする |
| 任意形状mask | POD / masked POD | DMD | 現行PODはmask内だけを扱う |
| 面積重みが重要 | weighted POD | POD | 現行area重みは要拡張 |
| 初期過渡と準定常で構造が異なる | windowed POD / windowed DMD | 全期間POD/DMD | 現行版では分解比較用途に限定推奨 |
| 周波数・減衰の診断 | Exact DMD | FFT | DMD eigenvalueの解釈には等間隔時刻が望ましい |
| 滑らかな矩形場 | DCT2 | POD | 高速な固定基底 |
| 周期的な矩形場 | FFT2 | DMD | 共役ペアと境界連続性に注意 |
| 円形領域 | Zernike | POD | 円盤の低次形状表現に向く |
| ノイズに強いOptimized/BOP-DMD | 将来のPyDMD adapter | Exact DMD | 現在の名称はfallback |

---

# 8. モード分解比較ワークフロー

## 8.1 実行フロー

```mermaid
sequenceDiagram
    participant U as 利用者
    participant R as nsmd.run
    participant D as DatasetLoader
    participant P as ModePreprocess
    participant M as Decomposer
    participant E as Metrics
    participant V as Visualization

    U->>R: preset=decomp_mvp
    R->>D: conditions.csv と field CSV読込
    D-->>R: SequenceDataset
    loop casesごと
        R->>P: trainでfit
        P-->>R: 前処理済みdataset
        R->>M: 分解器生成・fit
        loop sampleごと
            R->>M: transform と rank_sweep
            M-->>R: 係数・再構成
            R->>E: field/時間/境界誤差
            R->>V: panel・animation
        end
    end
    R->>V: 共通比較グラフ・HTML
    R-->>U: leaderboard と成果物
```

## 8.2 既定case

`configs/preset/decomp_mvp.yaml` には次が登録される。

```text
pod_svd
masked_pod
weighted_pod
windowed_pod
dmd_exact
dmd_optimized
windowed_dmd
dct2
fft2
zernike
bop_dmd
mrdmd
```

非対応ドメインの手法は、例外を捕捉して `SKIP` としてleaderboardへ記録する。

例：

- `domain=rectangle` では `zernike` がSKIP。
- `domain=disk` では `dct2` と `fft2` がSKIP。

## 8.3 モード数比較の意味

`rank_sweep` は $K$ を変えた再構成誤差を求める。

PODでは特異値順に並ぶため、通常は $K$ を増やすと誤差が単調に減少する。一方で、DMDは固有値返却順、DCT/FFTは低周波順、Zernikeは次数順である。したがって「同じ$K$」は完全に同じ情報量を意味しない。

比較時は次の3点を併用する。

1. `mode_count_vs_error_all.png`
2. 元場・再構成・誤差のパネル
3. 手法ごとの計算時間と解釈性

## 8.4 分解比較で保存される情報

```text
runs/decomp_compare/<run>/
├── configuration/resolved.yaml
├── inputs/dataset_manifest.json
├── plots/domain_preview.png
├── cases/
│   └── <case>/
│       ├── outputs/
│       │   ├── metrics_by_sample.csv
│       │   ├── metrics_by_k.csv
│       │   ├── metrics_by_time.csv
│       │   └── decomp_results.joblib
│       ├── states/
│       │   ├── mode_preprocess/state.joblib
│       │   ├── decomposer/state.joblib
│       │   ├── decomposer/coeff_meta.json
│       │   ├── decomposer/mode_meta.json
│       │   └── domain_meta.json
│       └── plots/
│           ├── mode_count_vs_error.png
│           ├── <sample>_panel.png
│           └── <sample>_animation.gif
├── comparison/
│   ├── leaderboard.csv
│   ├── metrics_by_k_all.csv
│   ├── metrics_by_time_all.csv
│   ├── mode_count_vs_error_all.png
│   └── leaderboard_rel_l2.png
└── decomp_report.html
```

---

# 9. 学習前処理

## 9.1 係数テーブルの生成

各サンプルの各時刻を1学習行に変換する。

$$
X_{s,j}=
\begin{bmatrix}
\boldsymbol{\mu}_s^{\mathsf T} & \psi(t_{s,j})^{\mathsf T}
\end{bmatrix}
$$

$$
Y_{s,j}=
\begin{bmatrix}
a_{s,1}(t_{s,j}) & \cdots & a_{s,K}(t_{s,j})
\end{bmatrix}
$$

例：

```text
Re, alpha, beta, t, t2, sin_2pi_t, cos_2pi_t
                     ↓
             mode coefficients 1..K
```

## 9.2 時間特徴

| 特徴 | 数式 | 意味 |
|---|---|---|
| `t` | $t$ | 線形な時間依存 |
| `t2` | $t^2$ | 曲率を持つ緩やかな過渡 |
| `sin_2pi_t` | $\sin(2\pi t)$ | 周期1に正規化された周期性 |
| `cos_2pi_t` | $\cos(2\pi t)$ | 位相を含む周期1の表現 |

`sin_2pi_t` と `cos_2pi_t` は、時刻が0から1へ正規化され、主周期が1に近いときに意味が明確である。実時間が秒であり周期が1秒でない場合は、時間正規化または別の周波数特徴が必要である。

## 9.3 モード選択

標準設定は `k: 8` で、先頭8係数だけを学習する。

```yaml
name: standardize_k_time_features
k: 8
```

- POD：先頭は特異値の大きい順なので妥当性が高い。
- DMD：先頭はエネルギー順ではないので、重要モード選択としては不十分。
- DCT/FFT：低周波順。
- Zernike：低次数順。

## 9.4 複素係数

DMDとFFTの係数は複素数である。現行版は

$$
[a_1,\ldots,a_K]
\mapsto
[\operatorname{Re}a_1,\ldots,\operatorname{Re}a_K,
 \operatorname{Im}a_1,\ldots,\operatorname{Im}a_K]
$$

へ展開する。

位相を直接学習する方式ではないため、$-\pi$ と $\pi$ の不連続を避けられる。

## 9.5 標準化

train行だけで `StandardScaler` をfitする。

$$
\tilde x_j=\frac{x_j-\mu_j}{\sigma_j}
$$

入力特徴と係数ターゲットの両方を標準化し、予測後に係数を元のスケールへ戻す。

---

# 10. 学習モデル

## 10.1 共通形式

全モデルは

```python
model.fit(X_train, Y_train)
Y_pred = model.predict(X)
```

という共通形式で扱われる。多出力に直接対応しない回帰器は、`MultiOutputRegressor` により係数成分ごとに別モデルを学習する。

## 10.2 モデル一覧

| モデル | コード上の実装 | 向く問題 | メリット | 注意点 |
|---|---|---|---|---|
| Ridge | `Ridge` | 条件と係数の関係が概ね線形 | 安定、高速、基準線として有用 | 強い非線形には弱い |
| ElasticNet | `MultiOutputRegressor(ElasticNet)` | 不要特徴や弱い係数依存を抑えたい | L1とL2の組合せ | 係数出力ごとに独立学習 |
| Kernel Ridge | `KernelRidge(kernel="rbf")` | 滑らかな非線形条件依存 | 多出力を直接扱える | 学習行数に対するメモリ・計算量が大きい |
| GPR | 出力ごとの `GaussianProcessRegressor` | 小規模データ、滑らかな補間 | GPの枠組みを利用 | 現行ワークフローは予測分散を保存しない |
| GBDT | 出力ごとの `GradientBoostingRegressor` | 非線形、条件相互作用 | スケールに比較的頑健 | 時刻の連続外挿は苦手 |
| SVR | 出力ごとのRBF `SVR` | 中小規模の非線形回帰 | 強い非線形境界を表現可能 | 出力数と行数が増えると重い |

## 10.3 Ridge

目的関数は

$$
\min_B
\|Y-XB\|_F^2+\alpha\|B\|_F^2
$$

である。最初に確認すべき基準モデルであり、Ridgeが十分高精度なら、複雑なモデルを採用する必要は少ない。

## 10.4 ElasticNet

各係数出力に対して概念的に

$$
\min_{\boldsymbol{\beta}}
\frac{1}{2n}\|\boldsymbol{y}-X\boldsymbol{\beta}\|_2^2
+\alpha\rho\|\boldsymbol{\beta}\|_1
+\frac{\alpha(1-\rho)}{2}\|\boldsymbol{\beta}\|_2^2
$$

を解く。条件数が多い場合の特徴選択性があるが、本コードの典型的な少数条件ではRidgeとの差が小さい場合もある。

## 10.5 Kernel Ridge

RBF kernel

$$
k(\boldsymbol{x},\boldsymbol{x}')=
\exp(-\gamma\|\boldsymbol{x}-\boldsymbol{x}'\|_2^2)
$$

により、滑らかな非線形写像を学習する。条件空間内の補間には有力だが、大規模データではkernel行列が重くなる。

## 10.6 Gaussian Process Regression

現行コードは

$$
k=k_{\mathrm{RBF}}+k_{\mathrm{White}}
$$

を使い、出力係数ごとに独立GPを学習する。optimizerは `None` であり、kernel hyperparameterの最適化は行わない。またGPRが計算できる予測標準偏差は、現行共通wrapperの `predict()` では取得・保存しない。

## 10.7 GBDT

現行実装は設定名に `max_leaf_nodes` があるが、実際には classic `GradientBoostingRegressor` を使い、主に

- `n_estimators`
- `learning_rate`
- `max_depth`

を使用する。`max_leaf_nodes` は現在使用されない。

## 10.8 SVR

RBF kernelによるepsilon-insensitive regressionを係数ごとにfitする。係数数が多いとモデル数も増える。

## 10.9 現在の計算量制御

| モデル | 制御 |
|---|---|
| Kernel Ridge | `max_train_rows` を超えるとランダムsubsample |
| GPR | 既定 `max_train_rows=5000` |
| SVR | 既定 `max_train_rows=10000` |
| Ridge / ElasticNet / GBDT | 原則全train行を使用 |

subsampleの乱数seedはラッパー内部の固定値42であり、設定の `seed` とは連動していない。

## 10.10 学習方式の重要な性質

各時刻を独立行として扱うため、モデルは

$$
(\boldsymbol{\mu},t)\mapsto\boldsymbol{a}
$$

を学習する。直前時刻の状態を入力しない。

### メリット

- 単一条件と時刻列だけで推論できる。
- 一般的な表形式回帰器を利用できる。
- 実装・運用が単純である。

### 限界

- 履歴依存、ヒステリシス、多安定性を表現できない。
- 同じ条件と時刻に複数状態が存在する問題には適さない。
- 時間外挿は保証されない。

---

# 11. 学習比較ワークフロー

## 11.1 処理フロー

```mermaid
flowchart TD
    A["decomp_compareのcase"] --> B["decomp_results.joblib"]
    B --> C["各sample・各時刻の係数行を生成"]
    C --> D["train行だけで標準化fit"]
    D --> E["Ridge"]
    D --> F["ElasticNet"]
    D --> G["Kernel Ridge"]
    D --> H["GPR"]
    D --> I["GBDT"]
    D --> J["SVR"]
    E --> K["係数予測"]
    F --> K
    G --> K
    H --> K
    I --> K
    J --> K
    K --> L["分解器で逆変換"]
    L --> M["field誤差・時間誤差・境界誤差"]
    M --> N["model leaderboard"]
```

## 11.2 データ分割

splitは `conditions.csv` のサンプル単位で付与される。学習表では同一サンプルの全時刻が同じsplitを保持するため、条件サンプル単位のリークを避けられる。

ただし、`split` 列が無ければ全サンプルがtrainになる。実用評価では必ずtest条件を用意する。

## 11.3 field空間での再評価

係数誤差だけではなく、予測係数を分解器で場へ戻し、元の時空間分布と比較する。

これは重要である。低エネルギーモードの係数誤差が大きくてもfield誤差は小さい場合がある一方、支配モードの小さな係数誤差がfieldで大きな誤差になる場合がある。

## 11.4 保存物

```text
runs/train_compare/<run>/
├── configuration/resolved.yaml
├── inputs/upstream_manifest.json
├── models/
│   └── <model>/
│       ├── states/
│       │   ├── model.joblib
│       │   ├── train_preprocess.joblib
│       │   └── model_meta.json
│       ├── outputs/
│       │   ├── coeff_metrics.csv
│       │   ├── field_metrics.csv
│       │   ├── field_metrics_by_time.csv
│       │   └── pred_by_sample.joblib
│       └── plots/
│           ├── <sample>_panel.png
│           └── <sample>_animation.gif
├── comparison/
│   ├── model_leaderboard.csv
│   ├── best_model.txt
│   └── model_leaderboard_rel_l2.png
└── train_report.html
```

## 11.5 最良モデルの選択

現在は `test_field_rel_l2_mean` の小さい順に並べ、先頭モデル名を `best_model.txt` に保存する。

設定に `selection.primary_metric` はあるが、現行コードではこの値を動的には使用せず、実装上は `test_field_rel_l2_mean` 固定である。

---

# 12. 単一条件推論

## 12.1 処理

```mermaid
sequenceDiagram
    participant U as 利用者
    participant I as infer_single
    participant T as 学習済みmodel
    participant P as train_preprocess
    participant D as decomposer

    U->>I: 1行の条件CSVと時刻範囲
    I->>T: 学習済みmodelを読込
    I->>P: 条件と時刻から特徴量生成・標準化
    P-->>T: X_query
    T-->>I: 予測係数
    I->>P: 係数スケールを復元
    I->>D: inverse_transform
    D-->>I: 前処理空間のfield
    I->>I: train mean fieldを加算
    I-->>U: pred_field.csv / npz / gif
```

## 12.2 時刻指定

現行版は `linspace` のみである。

```yaml
time:
  mode: linspace
  start: 0.0
  stop: 1.0
  num: 51
```

## 12.3 出力CSV

```csv
x,y,t,f_pred
0.0,0.0,0.0,0.123
0.032,0.0,0.0,0.127
```

mask外点は出力しない。

## 12.4 推論アニメーションの解釈

推論時は真値がないため、現行コードは既存の3パネル描画関数を再利用し、予測を「Original」と「Reconstructed」の両方へ渡す。そのためErrorは常に0になる。

`pred_animation.gif` は **予測場の時間変化を見るための表示** であり、精度検証ではない。

## 12.5 推論時の重要注意

- 条件範囲外の外挿警告はない。
- 時刻範囲外の外挿警告はない。
- 不確実性は出力しない。
- 上流の分解がwindowed法の場合、最初の窓の基底だけで逆変換される。
- `temporal_mean` や `initial` 前処理は未知条件で足し戻せないため、`train_mean_field` を使う。

---

# 13. 評価指標

## 13.1 相対L2誤差

ドメインmask内で

$$
\mathrm{RelL2}
=
\frac{
\sqrt{\sum_t\sum_i w_i\left(f_{t,i}-\hat f_{t,i}\right)^2}
}{
\sqrt{\sum_t\sum_i w_i f_{t,i}^2}+\varepsilon
}
$$

を計算する。

- 0に近いほど良い。
- 場の絶対スケールが異なるサンプルを比較しやすい。
- 真値がほぼ0の時刻では時間別相対誤差が大きくなりやすい。

## 13.2 RMSE

$$
\mathrm{RMSE}
=
\sqrt{\frac{1}{N}\sum_{n=1}^{N}(f_n-\hat f_n)^2}
$$

単位を持つ絶対誤差であり、装置許容誤差と比較しやすい。

## 13.3 MAE

$$
\mathrm{MAE}
=
\frac{1}{N}\sum_{n=1}^{N}|f_n-\hat f_n|
$$

RMSEより局所的な大誤差の影響が弱い。

## 13.4 最大絶対誤差

$$
E_{\max}=\max_n|f_n-\hat f_n|
$$

局所ピーク、境界、補完異常の検出に使う。

## 13.5 時間別誤差

各時刻で

$$
E(t_j)=
\frac{\|\boldsymbol{x}(t_j)-\hat{\boldsymbol{x}}(t_j)\|_2}
{\|\boldsymbol{x}(t_j)\|_2+\varepsilon}
$$

を求める。過渡区間だけ誤差が増えるか、準定常で安定するかを確認できる。

現行 `metrics_by_time()` はdomain weightsを使用せず、mask内の通常L2を使う。

## 13.6 境界・内部誤差

maskを2画素erodeし、失われる帯を境界bandとする。

```text
boundary = mask - eroded(mask, width=2)
interior = mask - boundary
```

- `boundary_rel_l2`：境界付近の再構成性能
- `interior_rel_l2`：内部領域の性能

補間や固定基底の境界影響を判断するのに有用である。

## 13.7 係数誤差

$$
\mathrm{CoeffRMSE}
=
\sqrt{\operatorname{mean}(|A-\hat A|^2)}
$$

$$
R^2
=1-
\frac{\sum|A-\hat A|^2}
{\sum|A-\bar A|^2+\varepsilon}
$$

複素係数では絶対値二乗を使う。

## 13.8 Leaderboardの読み方

### 分解比較

主要列：

```text
test_rel_l2_mean
 test_rel_l2_p95
 test_boundary_rel_l2_mean
 test_interior_rel_l2_mean
 fit_time_sec
 transform_time_sec
```

### 学習比較

主要列：

```text
test_field_rel_l2_mean
 test_field_rel_l2_p95
 test_coeff_rmse
 test_coeff_r2
 fit_time_sec
 predict_time_sec
```

単一の順位だけでなく、次を確認する。

1. 平均誤差
2. p95誤差
3. 最悪サンプルのアニメーション
4. 過渡時刻の誤差
5. 境界誤差
6. モード数と誤差の曲線
7. 計算時間

---

# 14. 可視化の見方

## 14.1 Original / Reconstructed / Error

パネルは次の3列である。

```text
Original | Reconstructed | Error
```

- OriginalとReconstructedは同じ `vmin`, `vmax` を使用する。
- Errorは0を中心とした対称範囲を使う。
- スケールは2–98 percentileで決めるため、極端な外れ値は飽和する場合がある。

### 観察すべき点

| 観点 | 問題の兆候 |
|---|---|
| ピーク位置 | 再構成ピークがずれる |
| 符号 | 正負の領域が反転・消失する |
| 境界 | mask境界にリング状誤差が出る |
| 移動構造 | 進行するピークがぼやける |
| 過渡 | 初期だけ大誤差になる |
| 準定常 | 周期振幅や位相がずれる |

## 14.2 アニメーション

最大80フレームへ間引いてGIFを作る。元時系列が80時刻を超える場合、全時刻を表示しない。

アニメーションは平均誤差では見えない次を発見しやすい。

- 位相遅れ
- ピーク移動の遅れ
- 短時間burstの欠落
- 境界artifactの発生時刻
- 符号反転

## 14.3 モード数対誤差

理想的には、少数モードで急速に誤差が下がり、その後plateauになる。plateauの直前が実用的なrank候補である。

ただし、DMDやFFTではモード順の性質により非単調になる可能性がある。

---

# 15. 設定システム

## 15.1 現行方式

依存にはHydraが含まれるが、`run.py` は `@hydra.main` を使用しない。`core/config.py` が次を独自実装する。

- `preset=<name>` の選択
- `${load:group/name}` の展開
- `domain=disk` のようなconfig group置換
- `domain.grid.nx=128` のようなdot override
- YAML形式のlist/dict override

このため、実用上はHydra風に操作できるが、標準Hydraの全機能を持つわけではない。

## 15.2 使用できる主なgroup

```text
dataset
 domain
 mode_preprocess
 decompose
 train_preprocess
 model
 eval
 viz
```

## 15.3 preset

| preset | workflow |
|---|---|
| `validate` | `validate_dataset` |
| `decomp_mvp` | `decomp_compare` |
| `train_mvp` | `train_compare` |
| `infer_single` | `infer_single` |

## 15.4 CLI override例

```bash
python -m nsmd.run \
  preset=decomp_mvp \
  dataset.condition_csv=data/conditions.csv \
  domain=rectangle \
  domain.grid.nx=128 \
  domain.grid.ny=96 \
  viz.make_animation=false
```

caseを1つへ限定する例：

```bash
python -m nsmd.run \
  preset=decomp_mvp \
  'cases=[{name: pod_svd, mode_preprocess: basic, decompose: pod_svd}]'
```

## 15.5 標準Hydraとの相違

| 機能 | 標準Hydra | 現行nsmd |
|---|---:|---:|
| config group | 対応 | 独自方式で対応 |
| CLI dot override | 対応 | 対応 |
| Defaults List | 対応 | `${load:...}` 独自展開 |
| `--multirun` | 対応 | 未対応 |
| launcher/plugin | 対応 | 未対応 |
| `hydra.utils.instantiate` | 対応 | 未使用。独自registryを使用 |
| Hydra自動run dir | 対応 | 独自 `make_run_dir()` |

独自registryは、configから任意Python pathを実行せず、登録済み名称だけを許可するため、構造を単純に保つ利点がある。

---

# 16. 実行方法

## 16.1 インストール

プロジェクトルートで編集可能インストールを推奨する。

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -U pip
pip install -e .
```

インストールせずに実行する場合：

```bash
PYTHONPATH=src python -m nsmd.run ...
```

## 16.2 デモデータ作成

```bash
python examples/make_demo_data.py
```

デモは、3つの条件 `Re`, `alpha`, `beta` に依存する低rank的な時間変化場を作る。

## 16.3 データ検証

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=validate \
  dataset.condition_csv=examples/data/conditions.csv \
  domain=rectangle
```

最初に確認するファイル：

```text
runs/validate_dataset/latest/outputs/data_quality.csv
runs/validate_dataset/latest/plots/domain_preview.png
runs/validate_dataset/latest/validate_report.html
```

## 16.4 分解比較

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=decomp_mvp \
  dataset.condition_csv=examples/data/conditions.csv \
  domain=rectangle \
  viz.make_animation=false
```

計算時間を抑えた最初の確認：

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=decomp_mvp \
  dataset.condition_csv=examples/data/conditions.csv \
  domain=rectangle \
  domain.grid.nx=16 \
  domain.grid.ny=16 \
  viz.make_animation=false \
  'cases=[{name: pod_svd, mode_preprocess: basic, decompose: pod_svd}]'
```

## 16.5 学習比較

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=train_mvp \
  upstream.decomp_run=runs/decomp_compare/latest \
  upstream.case=pod_svd \
  viz.make_animation=false
```

現行版では、上流caseとして次を推奨する。

```text
pod_svd
masked_pod
weighted_pod
dmd_exact
dct2
fft2
zernike
```

`windowed_pod`、`windowed_dmd`、代替 `mrdmd` は学習上流に非推奨である。

## 16.6 単一条件推論

```bash
PYTHONPATH=src python -m nsmd.run \
  preset=infer_single \
  upstream.train_run=runs/train_compare/latest \
  upstream.model_case=best \
  query.condition_csv=examples/data/query_condition.csv \
  time.num=51
```

---

# 17. 非データサイエンティスト向けの推奨運用手順

## 17.1 全体の判断フロー

```mermaid
flowchart TD
    A["データ取得完了"] --> B["validate_dataset"]
    B --> C{"FAILまたは大きなWARN"}
    C -->|はい| D["座標・時刻・欠測・domain設定を修正"]
    D --> B
    C -->|いいえ| E["decomp_compare"]
    E --> F{"少数モードで誤差が十分小さいか"}
    F -->|いいえ| G["前処理・ドメイン・計測密度を見直す"]
    G --> E
    F -->|はい| H["静止画とGIFで局所誤差を確認"]
    H --> I{"過渡・境界で許容可能か"}
    I -->|いいえ| J["別分解法またはrankを検討"]
    J --> E
    I -->|はい| K["train_compare"]
    K --> L["test条件のfield誤差を比較"]
    L --> M{"推論精度が許容範囲か"}
    M -->|いいえ| N["条件点追加・特徴量・モデルを見直す"]
    N --> K
    M -->|はい| O["infer_single"]
```

## 17.2 最初の分解比較

1. PODを必ず含める。
2. 矩形で滑らかならDCT2を含める。
3. 周期境界ならFFT2を含める。
4. 円形ならZernikeを含める。
5. 振動や減衰の診断をしたいならExact DMDを含める。
6. 初期過渡と後半の構造が明確に異なる場合、windowed法を分解比較だけに使う。

## 17.3 rankの決め方

単に最大rankを採用せず、次を満たす最小rankを選ぶ。

- test RelL2が要求値以下。
- 境界誤差が許容値以下。
- 過渡時刻の誤差ピークが許容可能。
- GIFで重要構造が残る。
- 学習モデルが係数を予測できる。

## 17.4 学習モデルの試す順序

推奨順：

```text
Ridge
  ↓
Kernel Ridge / GPR
  ↓
GBDT / SVR
  ↓
ElasticNetは特徴選択性を確認したい場合
```

Ridgeで十分なら、運用性・説明性・速度の観点でRidgeを優先する。

## 17.5 推論結果を信頼する前の確認

- query条件がtrain/test条件範囲内か。
- 推論時刻が学習時刻範囲内か。
- 最も近いtestサンプルでモデルが良好か。
- peak位置、符号、境界挙動が物理的に妥当か。
- 必要に応じ、実測1ケースで推論を検証する。

---

# 18. データ品質検証の現状

## 18.1 現在出力される品質情報

| 列 | 内容 |
|---|---|
| `sample_id` | サンプルID |
| `split` | train / val / test |
| `field_csv` | 読込ファイル |
| `n_rows` | 元CSV行数 |
| `n_time` | 一意時刻数 |
| `missing_rate_after_grid` | 格子化後のmask内NaN率 |
| `out_of_domain_mask_rate` | 格子全体に占めるmask外率 |
| `t_min`, `t_max` | 時刻範囲 |
| `status` | OK / WARN / FAIL |

判定は単純である。

```text
missing_rate_after_grid > 0.01 なら WARN
n_time < 2 なら FAIL
```

## 18.2 列名の注意

`out_of_domain_mask_rate` は、入力点がdomain外だった比率ではなく、解析格子のうちmask外であるセルの比率である。円形maskでは、正常でも値が大きくなる。

## 18.3 現在未検査の項目

- 重複座標行
- 条件値のNaN
- 単位不一致
- 時刻間隔の不均一性
- サンプル間の時刻列不一致
- 線形補間に必要な点配置の退化
- 異常値・センサー飽和
- train / val / testの条件分布偏り
- query条件の外挿距離

装置データで運用する場合、これらは事前処理または将来拡張で補う必要がある。

---

# 19. Artifactと再利用

## 19.1 runディレクトリ

`make_run_dir()` は

```text
<output_root>/<workflow>/<run_name>
```

を作る。presetの `run_name` は固定名なので、同名が存在すると `_1`, `_2`, ... を付与する。

成功すれば

```text
runs/<workflow>/latest
```

というsymlinkを最新runへ張る。Windowsや権限制限環境でsymlink作成に失敗した場合、例外は無視されるため `latest` が作られない可能性がある。

## 19.2 joblib state

分解器、前処理、学習モデルをjoblibで保存する。

```text
state.joblib
model.joblib
train_preprocess.joblib
```

### 注意

- joblib / pickle形式は、信頼できないファイルを読み込んではならない。
- Python、NumPy、scikit-learnの大きなversion変更で互換性が失われる可能性がある。
- 現行manifestにはgit commit、package version、dependency lockが自動保存されない。

## 19.3 JSON metadata

| ファイル | 内容 |
|---|---|
| `coeff_meta.json` | rank、複素数か、real/imag packingなど |
| `mode_meta.json` | 特異値、固有値、基底index、Zernike labelなど |
| `domain_meta.json` | domain名、shape、有効点数 |
| `model_meta.json` | モデル概要、学習前処理、上流run |

---

# 20. 拡張方法

## 20.1 新しい分解器

1. `src/nsmd/plugins/decomposers/` に実装を追加する。
2. 共通メソッドを実装する。
3. `@register_decomposer("name")` で登録する。
4. `configs/decompose/name.yaml` を追加する。
5. smoke testを追加する。

概念例：

```python
@register_decomposer("my_decomp")
def create_my_decomp(cfg):
    return MyDecomposer.from_config(cfg)
```

`processes/decomp_compare.py` を変更せずにcaseへ追加できる。

## 20.2 新しい学習モデル

1. `fit(X, Y)`、`predict(X)`、`meta()` を持つクラスを作る。
2. `@register_model("my_model")` で登録する。
3. `configs/model/my_model.yaml` を追加する。
4. `train_mvp.yaml` のmodelsへ追加する。

## 20.3 新しいモード前処理

現在の前処理は、step名を `ModePreprocessPipeline.transform_sample()` の分岐へ追加する方式である。小規模MVPとして単純だが、step数が増えると1ファイルが肥大化する。

今後拡張する場合は、必要になった時点でのみ各stepを小クラスへ分割するのがよい。現時点で過度な抽象化は不要である。

## 20.4 レジストリの利点

- processと具体モデルを分離できる。
- 設定から任意Pythonコードを直接実行しない。
- 使用可能な手法名を一覧化しやすい。
- typoを早期に `Unknown decomposer/model` として検出できる。

---

# 21. 現行コードの制約と優先改善点

## 21.1 解析精度に直接影響する項目

| 優先度 | 課題 | 影響 | 推奨改善 |
|---:|---|---|---|
| 高 | Optimized/BOP/mrDMDがfallback | 手法比較結果を誤解しうる | PyDMD adapterまたはnative実装へ置換 |
| 高 | Windowed法の学習逆変換が最初の窓基底 | 予測fieldが分解比較時と一致しない | window IDを学習対象に含め、窓別逆変換・blendを実装 |
| 高 | 時間リサンプリング未実装 | 不等間隔・サンプル間不一致でDMD/windowが不適切 | 共通時刻gridへの補間を実装 |
| 高 | area weightsが全1 | 円形・非一様格子で重み付きPODの意味が弱い | セル面積または求積重みを計算 |
| 中 | DMDモード順が未整理 | rank sweepとfirst-k学習が不安定 | 振幅・再構成寄与・周波数等でmode selection |
| 中 | FFT共役ペアを保証しない | 低rank再構成が歪む | 実数場向け共役ペア単位のmode pack |
| 中 | GPR不確実性未出力 | 推論信頼度を判断できない | `return_std` をmodel resultへ追加 |
| 中 | 外挿検出なし | 未知条件で過信しやすい | 条件範囲・最近傍距離を保存・表示 |

## 21.2 運用・再現性

| 優先度 | 課題 | 推奨改善 |
|---:|---|---|
| 中 | `seed` が全乱数処理へ連動しない | model wrapperへseedを渡す |
| 中 | package/git/dependency情報を保存しない | run manifestへversion・commit・environmentを追加 |
| 中 | `latest` がsymlink依存 | `latest.txt` またはrun indexを併用 |
| 中 | joblib互換性 | environment lockとschema versionを保存 |
| 低 | HTMLレポートが基本表のみ | 重要図と注意点を統合した利用者向けreportへ改善 |

## 21.3 データ品質

| 優先度 | 課題 | 推奨改善 |
|---:|---|---|
| 高 | 時刻間隔・時刻一致を検査しない | dataset validatorへ追加 |
| 中 | 重複点・条件NaNを検査しない | quality tableへ追加 |
| 中 | 補完率の詳細がない | 線形補間点率・最近傍fallback率を分離 |
| 中 | 単位metadataがない | dataset schemaへunitsを追加 |

---

# 22. テストの範囲

## 22.1 現在のテスト

`tests/test_smoke.py` は、次の一連の処理を小さな格子で確認する。

1. POD分解比較を実行する。
2. Ridge学習比較を実行する。
3. 最良モデルで単一条件推論を実行する。
4. 主要出力ファイルの存在を確認する。

本レポート作成時の提供環境では、次を実行し成功した。

```text
pytest -q
1 passed
```

## 22.2 現在テストされないもの

- 全分解器の数値正当性
- DMD固有値の既知解との一致
- 円形Zernikeの直交性・再構成精度
- 任意mask読込
- 全学習モデル
- 欠測・不等間隔時刻
- Windowsの `latest` handling
- 大規模データ性能
- 保存stateのversion互換性

このため、smoke test成功は「主要ワークフローが接続されている」ことを示すが、「全手法の科学的正確性」を保証するものではない。

---

# 23. サンプルデータの意味

`examples/make_demo_data.py` は、$32\times32$格子、25時刻、5条件を生成する。

場は概ね次の3成分からなる。

$$
f(x,y,t)=
\sin(\pi x)\sin(\pi y)\cos(\omega t)
$$

$$
+0.3\beta\cos(2\pi x)\sin(\pi y)\sin(\omega t)
$$

$$
+0.25e^{-dt}
\exp\!\left(
-\frac{(x-0.25-0.2t)^2+(y-0.55)^2}{0.02}
\right)
$$

ここで

$$
\omega=2\pi(1+0.2\alpha),\qquad
d=0.2+0.0001\,Re
$$

である。

- 第1項：基本振動モード
- 第2項：条件 $\beta$ に依存する別の振動モード
- 第3項：移動しながら減衰する過渡Gaussian構造

このため、POD/DMDと条件回帰を確認するsmoke dataとして適している。一方、実験ノイズ、欠測、複雑境界、強い非線形性は含まない。

---

# 24. 用語集

| 用語 | 意味 |
|---|---|
| スナップショット | ある時刻の2次元場を1本のベクトルへしたもの |
| モード | 場を構成する代表的な空間パターン |
| 係数 | 各時刻における各モードの強さ |
| rank / モード数 | 再構成に使用するモード数 |
| 再構成 | 係数とモードから元の場を近似すること |
| train | モード・前処理・回帰モデルのfitに使う条件 |
| val | 手法・parameter選択の確認用条件 |
| test | 最終的な未知条件性能を評価する条件 |
| mask | 解析対象となる有効格子点 |
| POD | エネルギー・分散を効率よく表現するデータ駆動直交基底 |
| DMD | 時系列の線形写像から動的モードと固有値を求める手法 |
| DCT | 余弦関数による固定基底展開 |
| FFT | 複素指数関数による周期基底展開 |
| Zernike | 単位円盤上の直交多項式基底 |
| RelL2 | 真値の大きさで正規化したL2誤差 |
| p95 | サンプル誤差の95 percentile。悪い側の挙動を見る指標 |

---

# 25. Cylinder Flow `u_star` ベンチマーク

本章では、`prepared_datasets/cylinder_flow_Re100_142_v1_56cases_u_star_64x16_t194` を対象に実行したフルベンチマークをまとめる。前章までが `nsmd` 全体の利用・設計説明であるのに対し、本章は具体的な流体データに対して、分解手法、モード集合、係数学習、推論結果をどう読むかを示す実例である。

今回の実行で使用した主な成果物は次である。

| 種類 | パス | 主な内容 |
|---|---|---|
| 全体HTML | [`runs/cylinder_flow_u_star_full/overall_report/cylinder_flow_u_star_full_report.html`](runs/cylinder_flow_u_star_full/overall_report/cylinder_flow_u_star_full_report.html) | split、分解、学習、推論、代表アニメーション |
| 解釈レポート | [`runs/cylinder_flow_u_star_full/overall_report/interpretation/interpretation_report.html`](runs/cylinder_flow_u_star_full/overall_report/interpretation/interpretation_report.html) | 判断用グラフと簡潔な考察 |
| R2/MSE詳細 | [`runs/cylinder_flow_u_star_full/overall_report/r2_mse_plots/r2_mse_report.html`](runs/cylinder_flow_u_star_full/overall_report/r2_mse_plots/r2_mse_report.html) | R2、MSE、parity、Re方向誤差 |
| モード診断 | [`runs/cylinder_flow_u_star_full/overall_report/mode_diagnostics/mode_diagnostics_report.html`](runs/cylinder_flow_u_star_full/overall_report/mode_diagnostics/mode_diagnostics_report.html) | mode weight、寄与モード、mode contribution GIF |
| 分解比較 | [`runs/cylinder_flow_u_star_full/decomp_compare/decomp_compare_2/comparison/leaderboard.csv`](runs/cylinder_flow_u_star_full/decomp_compare/decomp_compare_2/comparison/leaderboard.csv) | 分解手法別の field 再構成評価 |
| mode set比較 | [`runs/cylinder_flow_u_star_full/decomp_compare/decomp_compare_2/comparison/mode_set_leaderboard.csv`](runs/cylinder_flow_u_star_full/decomp_compare/decomp_compare_2/comparison/mode_set_leaderboard.csv) | prefix / field_greedy のモード集合評価 |
| 学習比較 | [`runs/cylinder_flow_u_star_full/overall_report/overall_model_leaderboard.csv`](runs/cylinder_flow_u_star_full/overall_report/overall_model_leaderboard.csv) | 分解手法、mode set、学習モデルの横断比較 |
| 推論結果 | [`runs/cylinder_flow_u_star_full/infer_single/infer_current_best`](runs/cylinder_flow_u_star_full/infer_single/infer_current_best) | Re=121.0 の予測 field、係数、GIF |

## 25.1 問題設定

対象は円柱後流の非定常2次元場であり、Reynolds数を変えた複数ケースの `u_star` 分布を扱う。装置開発・解析利用の観点では、単に1つの予測場を出すだけでなく、次の判断ができる必要がある。

1. 取得データは解析に使える品質か。
2. どの分解手法が、少数モードで場をよく再構成できるか。
3. 分解係数は Re と時刻から学習しやすいか。
4. 未知または未使用 Re に対して、どの程度の field 誤差で予測できるか。
5. 誤差が Re 範囲、時刻、境界付近、特定モードに偏っていないか。

### データセットの概要

| 項目 | 内容 |
|---|---|
| データセット | `cylinder_flow_Re100_142_v1_56cases_u_star_64x16_t194` |
| 物理量 | `u_star` |
| ケース数 | 56 cases |
| 条件変数 | `Re_case` |
| Re範囲 | 約 100.375 から 141.625 |
| 格子 | 64 x 16 |
| 時刻数 | 194 |
| 時刻範囲 | 0.0 から 7.0 |
| 有効点 | fluid mask 1015 points |
| 評価方針 | Re 昇順の interleaved holdout |
| train / val / test | 40 / 8 / 8 cases |

split は元の `conditions.csv` を直接上書きせず、派生ファイル `conditions_re_interleaved.csv` を作って付与した。Re 昇順 index を $i=0,\ldots,55$ とし、次の規則で分割している。

$$
\mathrm{split}(i)=
\begin{cases}
\mathrm{test}, & i \bmod 7 = 6,\\
\mathrm{val}, & i \bmod 7 = 3,\\
\mathrm{train}, & \mathrm{otherwise}.
\end{cases}
$$

これにより、test は `case_0006, 0013, 0020, 0027, 0034, 0041, 0048, 0055`、val は `case_0003, 0010, 0017, 0024, 0031, 0038, 0045, 0052` となる。単純な端点外挿ではなく、Re 範囲全体にわたって未使用点を挟む評価であるため、補間的な実用性能を見るベンチマークとして解釈する。

### 評価で見るべき量

field の誤差は、主に相対L2誤差、MSE、R2で見る。

$$
\mathrm{rel\_l2}
=
\frac{\left\|x-\hat{x}\right\|_2}
{\left\|x\right\|_2+\epsilon}
$$

$$
\mathrm{MSE}
=
\frac{1}{N}\sum_{i=1}^{N}(x_i-\hat{x}_i)^2
$$

$$
R^2
=
1-
\frac{\sum_i (x_i-\hat{x}_i)^2}
{\sum_i (x_i-\bar{x})^2+\epsilon}
$$

R2 は全体の説明率として直感的だが、今回の POD 系ではほぼ 1 に張り付きやすい。このため、手法間の差を見るときは rel_l2 と MSE を主に使い、R2 は補助的に確認する。

## 25.2 手法説明

今回のベンチマークは、既存の `nsmd` ワークフローをそのまま使い、次の順序で実行した。

```mermaid
flowchart LR
    A["conditions_re_interleaved.csv<br/>field CSV.gz"] --> B["validate_dataset"]
    B --> C["decomp_compare"]
    C --> D["mode_set_leaderboard.csv<br/>recommended_mode_sets.csv"]
    C --> E["train_compare<br/>selected decomposer + mode set"]
    D --> E
    E --> F["overall_model_leaderboard.csv"]
    F --> G["infer_single<br/>Re=121.0"]
    C --> H["decomposition plots / GIF"]
    E --> I["learning plots / GIF"]
    G --> J["pred_field.csv / npz / GIF"]
```

### 分解パイプライン

比較した分解手法は次である。

| case | 手法 | 主な目的 | 学習主力としての扱い |
|---|---|---|---|
| `pod_svd_rank64` | POD / SVD | 全体エネルギーを効率よく表す基準手法 | 主候補 |
| `weighted_pod_rank64` | 重み付きPOD | 面積重み付き内積の基準 | 主候補。ただし今回の重みは実質 uniform |
| `windowed_pod_rank32_w48_s24` | windowed POD | 時間局所構造の診断 | 学習では近似 inverse の制約に注意 |
| `dmd_exact_rank48` | exact DMD | 時間発展モード、固有値、振動構造を見る候補 | 主候補 |
| `windowed_dmd_rank24_w48_s24` | windowed DMD | 非定常 DMD 診断 | 学習では近似 inverse の制約に注意 |

分解時には rank sweep と mode set 評価を行った。`prefix_k` は先頭から $k$ 個のモードを使う集合であり、`field_greedy_k` は validation split の field 再構成誤差が下がるモードを1つずつ選ぶ集合である。

```mermaid
flowchart TD
    A["decomp results<br/>true coeff + true field"] --> B["prefix_k"]
    A --> C["field_greedy_k"]
    B --> D["train / val / test field metrics"]
    C --> D
    D --> E["mode_set_leaderboard.csv"]
    E --> F["recommended by val rel_l2<br/>test is report only"]
```

重要なのは、mode set の推奨選択に test split を使わないことである。test は最終確認値として保存し、選定は val 優先、val がない場合だけ train を使う。

### 学習パイプライン

学習は、分解係数 $a_k(t;\mu)$ を条件と時刻から予測する問題として扱う。

$$
\hat{\boldsymbol{a}}(t;\mathrm{Re})
=
g_\theta
\left(
\mathrm{Re},
t,
t^2,
\sin(2\pi t),
\cos(2\pi t)
\right)
$$

予測した係数を分解器の inverse transform に戻し、field 空間で再評価する。

$$
\hat{x}(x,y,t;\mathrm{Re})
=
\Phi\hat{\boldsymbol{a}}(t;\mathrm{Re})
+ \bar{x}_{\mathrm{train}}
$$

今回の学習候補は、計算量と安定性を考えて `ridge`、`elasticnet`、`gbdt`、`kernel_ridge_cylinder` とした。全体の最良選択は `val_field_rel_l2_mean` を優先し、test は最終報告値として扱った。

| 分解 | mode set | 学習モデル | 備考 |
|---|---|---|---|
| POD / weighted POD | `prefix_64` | ridge / elasticnet / gbdt / kernel ridge | 最良は kernel ridge |
| DMD | `prefix_48` | ridge / elasticnet / gbdt / kernel ridge | 最良は kernel ridge |
| DMD | `field_greedy_5`, `field_greedy_8` | ridge / elasticnet / gbdt / kernel ridge | 小さい mode set の比較候補 |

## 25.3 モード分解結果説明

分解そのものの再構成性能では、POD 系が最も高精度であった。特に `pod_svd_rank64` と `weighted_pod_rank64` は同じ結果になった。これは現在の cylinder domain で面積重みが実質的に uniform であり、weighted POD が通常 POD と同じ内積になっているためである。

| case | test rel_l2 mean | test MSE mean | test R2 mean | 解釈 |
|---|---:|---:|---:|---|
| `pod_svd_rank64` | 0.000756 | 7.45e-7 | 0.999997 | ほぼ完全に再構成 |
| `weighted_pod_rank64` | 0.000756 | 7.45e-7 | 0.999997 | POD と同等 |
| `windowed_pod_rank32_w48_s24` | 0.002107 | 5.63e-6 | 0.999981 | 十分高精度。ただし学習 inverse は近似 |
| `windowed_dmd_rank24_w48_s24` | 0.062057 | 4.49e-3 | 0.984761 | DMD 系としては安定 |
| `dmd_exact_rank48` | 0.065842 | 5.05e-3 | 0.982845 | POD 系より粗いが動的モード解釈に有用 |

![Decomposition R2 leaderboard](runs/cylinder_flow_u_star_full/overall_report/r2_mse_plots/decomp_leaderboard_r2.png)

*分解手法別の test R2。POD 系と windowed POD はほぼ1に近いため、R2だけでは差が読み取りにくい。*

![Decomposition MSE leaderboard](runs/cylinder_flow_u_star_full/overall_report/r2_mse_plots/decomp_leaderboard_mse.png)

*分解手法別の test MSE。R2よりも、POD系とDMD系の差が見やすい。*

### mode set 評価

今回追加した `mode_set_leaderboard.csv` により、各手法で「どのモード集合を学習へ渡すべきか」を分解段階で評価できるようになった。POD では先頭モードがエネルギー順に並ぶため `prefix_k` が自然であり、モード数を増やすほど再構成誤差は下がる。一方、DMD はモードが直交基底ではなく、モード番号順が重要度順とは限らない。

DMD の mode set 結果は次の通りである。

| DMD mode set | n_modes | val rel_l2 | test rel_l2 | test R2 | 解釈 |
|---|---:|---:|---:|---:|---|
| `prefix_4` | 4 | 0.480110 | 0.481671 | 0.081699 | 少なすぎて場を表せない |
| `prefix_8` | 8 | 0.773058 | 0.774046 | -1.370938 | 先頭モード追加で悪化 |
| `prefix_16` | 16 | 2.474579 | 2.476713 | -23.273529 | 非直交モードの部分和が不安定 |
| `prefix_24` | 24 | 2.782314 | 2.784698 | -29.685803 | さらに悪化 |
| `prefix_32` | 32 | 1.532961 | 1.534293 | -8.315332 | まだ不安定 |
| `prefix_48` | 48 | 0.065846 | 0.065842 | 0.982845 | 全rank利用で大きく改善 |
| `field_greedy_5` | 5 | 0.101221 | 0.101351 | 0.959352 | 少数モードでは良好 |
| `field_greedy_8` | 8 | 0.099150 | 0.099408 | 0.960893 | 少数モードでは最良 |

この結果は、DMD の「モード数を増やせば常に良くなる」という見方が危険であることを示す。POD のような直交射影では prefix k の誤差が単調に改善しやすいが、DMD のモードは非直交であり、部分集合の再構成がキャンセルや増幅を起こす。したがって DMD では、prefix sweep と field-space mode set 評価を分けて見る必要がある。

![First modes vs top contribution modes](runs/cylinder_flow_u_star_full/overall_report/interpretation/first_vs_top_mode_energy.png)

*先頭5モードと寄与上位5モードの違い。DMDでは重要モードが後方に現れるため、モード番号だけで重要度を判断しない。*

### 代表アニメーション

分解結果は静止画だけでは判断しづらいため、代表 case の GIF で、渦放出の位相、振幅、後流構造、誤差の時間変化を見る。

![POD decomposition animation case 0034](runs/cylinder_flow_u_star_full/decomp_compare/decomp_compare_2/cases/pod_svd_rank64/plots/case_0034_animation.gif)

*`pod_svd_rank64` の代表分解アニメーション。元場と再構成場の差が小さく、後流構造がよく保たれている。*

![DMD decomposition animation case 0034](runs/cylinder_flow_u_star_full/decomp_compare/decomp_compare_2/cases/dmd_exact_rank48/plots/case_0034_animation.gif)

*`dmd_exact_rank48` の代表分解アニメーション。POD より誤差は大きいが、周期的な動的構造の把握には有用である。*

mode contribution も確認した。POD の単一モードは空間構造を比較的安定して表す。一方、DMD の単一モードは振動・位相・成長減衰に関わる成分として解釈する方が自然である。

![POD mode 0 contribution](runs/cylinder_flow_u_star_full/overall_report/mode_diagnostics/mode_animation_pod_svd_rank64_case_0006_mode_00.gif)

*POD mode 0 の寄与アニメーション。主要な平均的・大域的構造を担う。*

![DMD mode contribution](runs/cylinder_flow_u_star_full/overall_report/mode_diagnostics/mode_animation_dmd_exact_rank48_case_0006_mode_12.gif)

*DMD の寄与上位モード例。DMDでは先頭モードではなく、後方のモードが再構成に効く場合がある。*

## 25.4 学習結果説明

分解再構成が良いことと、係数を条件・時刻から学習しやすいことは別である。分解段階では POD がほぼ完全な再構成を示したが、学習後の field 誤差は rel_l2 約 0.049 まで悪化する。これは、POD 係数そのものを Re と時刻特徴から近似する難しさが残るためである。

今回の横断比較では、最良は `pod_svd_rank64 / prefix_64 + kernel_ridge_cylinder` であった。`weighted_pod_rank64` も同値である。

| decomposer | mode set | model | test rel_l2 mean | test MSE mean | test R2 mean | 判断 |
|---|---|---|---:|---:|---:|---|
| `pod_svd_rank64` | `prefix_64` | `kernel_ridge_cylinder` | 0.049279 | 0.002866 | 0.990275 | 最良 |
| `weighted_pod_rank64` | `prefix_64` | `kernel_ridge_cylinder` | 0.049279 | 0.002866 | 0.990275 | 最良同等 |
| `pod_svd_rank64` | `prefix_64` | `gbdt` | 0.060767 | 0.004382 | 0.985118 | 次点 |
| `weighted_pod_rank64` | `prefix_64` | `gbdt` | 0.060767 | 0.004382 | 0.985118 | 次点 |
| `dmd_exact_rank48` | `prefix_48` | `kernel_ridge_cylinder` | 0.077697 | 0.007048 | 0.976081 | DMD最良 |
| `dmd_exact_rank48` | `field_greedy_8` | `kernel_ridge_cylinder` | 0.099672 | 0.011590 | 0.960667 | 小mode set候補 |
| `dmd_exact_rank48` | `field_greedy_5` | `kernel_ridge_cylinder` | 0.100629 | 0.011816 | 0.959900 | 小mode set候補 |
| `dmd_exact_rank48` | `prefix_48` | `gbdt` | 0.101644 | 0.012088 | 0.958959 | DMDではKRRより悪い |

![Learning model decomposer heatmap](runs/cylinder_flow_u_star_full/overall_report/interpretation/learning_model_decomposer_heatmap.png)

*分解手法と学習モデルの組み合わせ別 rel_l2。POD系 + kernel ridge が最も安定している。*

![Decomposition vs learning rel_l2](runs/cylinder_flow_u_star_full/overall_report/interpretation/decomp_vs_learning_rel_l2.png)

*分解のみの再構成誤差と、係数学習後の field 誤差の差。PODは分解では極めて良いが、学習で約5%の誤差になる。*

![DMD variant rel_l2](runs/cylinder_flow_u_star_full/overall_report/interpretation/dmd_variant_rel_l2.png)

*DMD の mode set variant 比較。今回の学習精度では、少数の field_greedy より `prefix_48` が良い。*

Re 方向の誤差を見ると、interleaved holdout の test case に対して大きな破綻は見られない。これは今回の評価が Re 範囲内の補間寄りであることにも注意する必要がある。範囲外 Re へ外挿する場合は、別途外挿 test を作るべきである。

![Best learning rel_l2 vs Re](runs/cylinder_flow_u_star_full/overall_report/interpretation/best_learning_rel_l2_vs_re.png)

*最良学習 pipeline の Re 方向誤差。Re 範囲内では大きな崩れはないが、外挿性能を保証する図ではない。*

### 学習後の代表アニメーション

![POD learning animation case 0034](runs/cylinder_flow_u_star_full/overall_report/learning_best_animations/pod_svd_rank64_kernel_ridge_cylinder_case_0034.gif)

*`pod_svd_rank64 + kernel_ridge_cylinder` の学習後予測。渦列の位相と振幅が比較的よく保たれている。*

![DMD learning animation case 0034](runs/cylinder_flow_u_star_full/overall_report/learning_best_animations/dmd_exact_rank48_kernel_ridge_cylinder_case_0034.gif)

*`dmd_exact_rank48 + kernel_ridge_cylinder` の学習後予測。POD系より誤差は大きいが、動的構造の比較対象として有用である。*

### Re=121.0 推論

最良 pipeline に基づき、`Re_case=121.0`、時刻 `0.0..7.0`、194点で単一条件推論を行った。出力は `pred_field.csv`、`pred_field.npz`、`pred_coeff.csv`、`pred_animation.gif` として保存されている。

| 項目 | 内容 |
|---|---|
| 推論run | [`runs/cylinder_flow_u_star_full/infer_single/infer_current_best`](runs/cylinder_flow_u_star_full/infer_single/infer_current_best) |
| model | `kernel_ridge_cylinder` |
| upstream case | `pod_svd_rank64` |
| condition | `Re_case = 121.0` |
| n_time | 194 |
| feature_names | `Re_case, t, t2, sin_2pi_t, cos_2pi_t` |

![Inference animation Re=121.0](runs/cylinder_flow_u_star_full/infer_single/infer_current_best/plots/pred_animation.gif)

*Re=121.0 の推論アニメーション。実測値との比較ではなく、選択済み surrogate による予測場として読む。*

## 25.5 まとめ

今回の cylinder flow `u_star` ベンチマークでは、実用的な予測精度という観点では POD 系が最も有用であった。理由は明確で、POD はこのデータの主要な空間変動を少数から中程度の直交モードで安定に表し、係数も kernel ridge によって Re と時刻特徴から比較的滑らかに学習できたためである。

### 今回の推奨

| 用途 | 推奨 | 理由 |
|---|---|---|
| Re 範囲内の補間予測 | `pod_svd_rank64 / prefix_64 + kernel_ridge_cylinder` | test rel_l2 約 0.049、test R2 約 0.990 |
| 装置・条件変更の傾向把握 | POD 系を主に使う | 誤差が小さく、比較表とアニメーションで判断しやすい |
| 動的構造の解釈 | DMD を併用 | 固有値・振動モードの解釈に向く |
| 小さい mode set の検討 | `field_greedy` を診断として使う | DMD では先頭モードが重要とは限らない |
| 厳密な外挿予測 | 追加検証が必要 | 今回の split は Re 範囲内補間寄り |

### DMD が有用になるケース

今回は最終 surrogate として POD が優勢だったが、DMD が不要という意味ではない。DMD は次のような状況で価値が高い。

- 周期、減衰、成長、位相速度など、時間発展の構造を明示的に見たい場合。
- 渦放出周波数や固有値の変化を条件ごとに比較したい場合。
- 単なる field 予測ではなく、支配的な動的モードの物理的解釈が重要な場合。
- train / test 間で時系列の位相ずれを解析したい場合。
- 将来、optimized DMD、BOP-DMD、mrDMD などを本実装に置き換え、不確実性や多解像度構造を評価したい場合。

特に、現在の `dmd_optimized`、`bop_dmd`、`mrdmd` は設定名として存在するが、完全な専用実装ではない。将来的に PyDMD adapter または native 実装を導入すると、今回の exact DMD では表現しきれない次の改善が期待できる。

| 将来手法 | 期待できる改善 |
|---|---|
| Optimized DMD | ノイズや非整数周期に対して、時間発展パラメータをより安定に推定できる可能性 |
| BOP-DMD | bagging によるロバスト性、不確実性評価、外れ値耐性 |
| mrDMD | 複数時間スケールの分離、非定常イベントの局所化 |
| phase-aware coefficient learning | DMD 係数の位相・振幅をより学習しやすい表現に変換 |
| window-aware inverse | windowed 系を学習主力として使うための窓別係数・窓別 inverse |

### 実務での使いどころ

装置開発・データ取得の担当者は、まず `data_quality.csv`、domain preview、代表 GIF、Re方向誤差を見るとよい。データが欠損していないか、時刻が揃っているか、渦構造が明らかに崩れていないかを確認できる。

解析担当者は、分解 leaderboard だけでなく、mode set leaderboard と learning leaderboard を合わせて見るべきである。分解再構成が良い手法が、必ずしも学習後に最良とは限らない。今回も POD は分解では rel_l2 約 0.00076 まで良いが、学習後は rel_l2 約 0.049 であり、学習の難しさが別に存在する。

運用・保守担当者は、今回のように結果の選定基準を val 優先にし、test を最終報告値として残す流れを維持するとよい。`mode_set_leaderboard.csv` と `overall_model_leaderboard.csv` があれば、後から新しい分解器や学習モデルを追加しても、同じ形式で比較できる。

今回の結論は次のように要約できる。

```text
今回の cylinder flow u_star では、
  予測実用: POD / weighted POD + kernel ridge が最良
  動的解釈: DMD は補助的に有用
  DMD mode 選択: prefix だけでなく field_greedy を見る価値がある
  外挿判断: 今回の split だけでは不足。別途外挿ベンチマークが必要
```

したがって、現時点で実務利用に進めるなら、POD 系を主 pipeline とし、DMD は物理的考察・将来拡張・動的構造診断のための副 pipeline として扱うのが妥当である。

---

# 26. 参考文献・公式資料

## モード分解・基底

1. [R1] L. Sirovich, “Turbulence and the Dynamics of Coherent Structures. Part I: Coherent Structures,” *Quarterly of Applied Mathematics*, 1987. DOI: [10.1090/qam/910462](https://doi.org/10.1090/qam/910462)
2. [R2] P. J. Schmid, “Dynamic Mode Decomposition of Numerical and Experimental Data,” *Journal of Fluid Mechanics*, 656, 2010. DOI: [10.1017/S0022112010001217](https://doi.org/10.1017/S0022112010001217)
3. [R3] J. H. Tu, C. W. Rowley, D. M. Luchtenburg, S. L. Brunton, J. N. Kutz, “On Dynamic Mode Decomposition: Theory and Applications,” *Journal of Computational Dynamics*, 2014. [arXiv:1312.0041](https://arxiv.org/abs/1312.0041)
4. [R4] J. N. Kutz, S. L. Brunton, B. W. Brunton, J. L. Proctor, *Dynamic Mode Decomposition: Data-Driven Modeling of Complex Systems*, SIAM, 2016. DOI: [10.1137/1.9781611974508](https://doi.org/10.1137/1.9781611974508)
5. [R5] T. Askham, J. N. Kutz, “Variable Projection Methods for an Optimized Dynamic Mode Decomposition,” *SIAM Journal on Applied Dynamical Systems*, 2018. DOI: [10.1137/M1124176](https://doi.org/10.1137/M1124176)
6. [R6] D. Sashidhar, J. N. Kutz, “Bagging, Optimized Dynamic Mode Decomposition for Robust, Stable Forecasting with Spatial and Temporal Uncertainty Quantification,” [arXiv:2107.10878](https://arxiv.org/abs/2107.10878)
7. [R7] J. N. Kutz, X. Fu, S. L. Brunton, “Multi-Resolution Dynamic Mode Decomposition,” [arXiv:1506.00564](https://arxiv.org/abs/1506.00564)
8. [R8] N. Ahmed, T. Natarajan, K. R. Rao, “Discrete Cosine Transform,” *IEEE Transactions on Computers*, 1974. DOI: [10.1109/T-C.1974.223784](https://doi.org/10.1109/T-C.1974.223784)
9. [R9] J. W. Cooley, J. W. Tukey, “An Algorithm for the Machine Calculation of Complex Fourier Series,” *Mathematics of Computation*, 1965. DOI: [10.1090/S0025-5718-1965-0178586-1](https://doi.org/10.1090/S0025-5718-1965-0178586-1)
10. [R10] P. Greengard, K. Serkh, “Zernike Polynomials: Evaluation, Quadrature, and Interpolation,” [arXiv:1811.02720](https://arxiv.org/abs/1811.02720)

## 回帰・機械学習

11. [R11] A. E. Hoerl, R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” *Technometrics*, 1970. DOI: [10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
12. [R12] H. Zou, T. Hastie, “Regularization and Variable Selection via the Elastic Net,” *Journal of the Royal Statistical Society: Series B*, 2005. DOI: [10.1111/j.1467-9868.2005.00503.x](https://doi.org/10.1111/j.1467-9868.2005.00503.x)
13. [R13] C. E. Rasmussen, C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006. [公式Web版](https://gaussianprocess.org/gpml/)
14. [R14] J. H. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *The Annals of Statistics*, 2001. DOI: [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
15. [R15] H. Drucker, C. J. C. Burges, L. Kaufman, A. Smola, V. Vapnik, “Support Vector Regression Machines,” *Advances in Neural Information Processing Systems 9*, 1997. [Proceedings](https://proceedings.neurips.cc/paper/1996/hash/d38901788c533e8286cb6400b40b386d-Abstract.html)
16. [R16] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, 12, 2011. [JMLR](https://www.jmlr.org/papers/v12/pedregosa11a.html)

## 実装・設定フレームワーク

17. [R17] Hydra公式ドキュメント, “Getting Started.” [https://hydra.cc/docs/intro/](https://hydra.cc/docs/intro/)
18. [R18] OmegaConf公式ドキュメント. [https://omegaconf.readthedocs.io/](https://omegaconf.readthedocs.io/)
19. [R19] PyDMD公式ドキュメント. [https://pydmd.github.io/PyDMD/](https://pydmd.github.io/PyDMD/)
20. [R20] scikit-learn公式ドキュメント, Multioutput Regression. [https://scikit-learn.org/stable/modules/multiclass.html#multioutput-regression](https://scikit-learn.org/stable/modules/multiclass.html#multioutput-regression)

---

# 27. 最終的な理解

本リポジトリは、時間変化する2次元分布を、説明可能な低次元モードへ分解し、その係数を条件値と時刻から回帰するための **軽量な比較・推論基盤** である。

最大の価値は、単一アルゴリズムを提供することではなく、次を同じデータ形式と出力形式で比較できる点にある。

```text
データ品質
  → ドメインと前処理
  → 複数モード分解
  → モード数別再構成
  → 複数係数学習モデル
  → field空間で再評価
  → 単一条件推論
```

現行MVPは可読性と接続性を優先しており、POD、Exact DMD、DCT2、FFT2、Zernike、複数のscikit-learn回帰器について、基本的なend-to-end処理が成立している。一方、Optimized DMD、BOP-DMD、mrDMD、時間リサンプリング、厳密な面積重み、windowed係数の学習逆変換などは、名称やhookはあるが完成実装ではない。

したがって、現時点で最も堅実な利用法は次である。

1. `validate_dataset` で入力とdomainを確認する。
2. PODを基準に、対象形状に応じてDCT2、FFT2、Zernike、Exact DMDを比較する。
3. mode countとfield再構成を静止画・GIFで確認する。
4. 学習上流には、単一の一貫した基底を持つ分解器を使う。
5. Ridgeを基準にKernel Ridge、GPR、GBDT、SVRを比較する。
6. test条件のfield誤差と局所構造を確認してから単一条件推論へ進む。

この前提を守れば、装置・計測担当者には結果を観察しやすく、解析担当者には複数手法を公平に試す入口となり、開発担当者には新しい分解器・モデルを追加しやすい基盤として利用できる。
