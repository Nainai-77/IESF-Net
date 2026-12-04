# IESF-Net

Source code and supporting verification materials for **Persistent Institutional Memory and Multiscale Text–Price Fusion for Carbon Allowance Price Forecasting in China's Regional Markets**.

IESF-Net integrates multiscale price dynamics, textual semantic and sentiment representations, and persistent institutional memory for next-observation carbon allowance price forecasting in the Hubei (HBEA), Guangdong (GDEA), Shanghai (SHEA), and Shenzhen (SZEA) markets.

## Repository structure

```text
IESF-Net/
├── configs/             # Data, model and experiment configurations
├── iesf/                # Data processing, decomposition, models and training
├── scripts/             # Pipeline, experiments and evaluation
├── tests/               # Automated unit tests
├── outputs_revision2/   # Archived 5-seed forecasts, placebo/audit files, and summary tables
├── DATA.md              # Data sources, formats and scope boundaries
└── requirements.txt
```

## Installation

Python 3.12.7 is the reference environment specified in the requirements file. Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Archived Outputs

Supporting experimental outputs for the revised manuscript are archived in `outputs_revision2/`. They include out-of-sample test prediction series across all four regional markets, model variants, and five evaluation seeds (`11, 23, 37, 53, 71`), training logs, run metadata, random-walk placebo outputs, subgroup masks, per-seed learned half-lives, and recomputed manuscript summary tables.

## Data and model inputs

See [DATA.md](DATA.md) for data sources, market coverage, input file formats, feature dimensions and temporal alignment. Third-party copyrighted full-text news documents and binary model checkpoints (`*.pt`) are not distributed in this repository; public out-of-sample forecast series, audit artifacts, and summary tables are provided in `outputs_revision2/`.

## Usage

With the input files arranged as described in `DATA.md`, prepare the model-ready data:

```bash
python scripts/run_pipeline.py --stages corpus encode pii decompose build --set paths.output_dir=outputs_reproduction
```

Run the research pipeline:

```bash
python scripts/run_pipeline.py --set paths.output_dir=outputs_reproduction
```

Model settings, chronological partitions and experiment configurations are provided in `configs/`. Use a separate output directory for new experiments to preserve the archived outputs in `outputs_revision2/`.

## Key implementations

| Component                          | Source file                                                  |
| ---------------------------------- | ------------------------------------------------------------ |
| Document preparation and alignment | [`iesf/data/corpus.py`](iesf/data/corpus.py)                 |
| Origin-wise CEEMDAN                | [`iesf/decomposition/ceemdan.py`](iesf/decomposition/ceemdan.py) |
| Frequency grouping                 | [`iesf/decomposition/grouping.py`](iesf/decomposition/grouping.py) |
| Institutional-action extraction    | [`iesf/text/pii_extractor.py`](iesf/text/pii_extractor.py)   |
| Institutional-action alignment     | [`iesf/text/pii_register.py`](iesf/text/pii_register.py)     |
| Persistent institutional memory    | [`iesf/models/pii_tam.py`](iesf/models/pii_tam.py)           |
| Forecasting model                  | [`iesf/models/iesf_net.py`](iesf/models/iesf_net.py)         |
| Training and prediction            | [`iesf/training/trainer.py`](iesf/training/trainer.py)       |

The point-in-time rules and data boundaries are described in [DATA.md](DATA.md). The `tests/` directory provides automated unit tests for the pipeline components.

## Extended experiments

The experiment configuration includes the institutional-memory controls, shared-encoder and uniform-window ablations, and four protocol-matched external architectures. All stochastic experiment suites use the configured evaluation seeds. Run `scripts/10_statistics.py` to generate repeated-run summaries, event-window and quiet-period analyses, and native-component errors. `scripts/11_interpretability.py` exports the learned decay rates and figure-origin metadata. The random-walk placebo is a separate run:

```bash
python scripts/16_leakage_checks.py --placebo --markets Hubei Guangdong
```
