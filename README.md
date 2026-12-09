<div align="right">

**English** · [Bahasa Indonesia](README.id.md)

</div>

# Opinia: Indonesian opinion analysis with sentiment, topics, trends and a reproducible experiment trail

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](#tech-stack)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](#tech-stack)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](#tech-stack)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](#tech-stack)

Opinia analyses Indonesian-language opinions: it labels sentiment, finds topics and shows trends over time. Data is imported, anonymised, cleaned, labelled in an annotation tool with measured agreement, then used to train several models that are compared under one protocol: TF-IDF with logistic regression and SVM, and a fine-tuned IndoBERT. The best model is served through an API on CPU, and results appear on a dashboard of sentiment, topics and trends. Every number can be traced to a data version, a configuration and a seed.

**Product form:** a data and machine-learning pipeline (Python), an inference API (FastAPI) and an analysis dashboard (Streamlit), with a full thesis documentation pack. The users are one team on laptops without a special GPU.

## Table of contents

- [Background](#background)
- [Roles and permissions](#roles-and-permissions)
- [Features](#features)
- [Benefits](#benefits)
- [Design reference](#design-reference)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Data model](#data-model)
- [Key flows](#key-flows)
- [Security and reliability](#security-and-reliability)
- [Testing](#testing)
- [Development phases](#development-phases)
- [Customization](#customization)
- [Status](#status)
- [Getting started](#getting-started)
- [Author](#author)

## Background

Students need an AI project with a correct experiment flow: data, labelling, comparison models, evaluation and error analysis. Many theses show a single accuracy number with nothing checkable behind it, a split that leaks, or labels from one person only. Small organisations have many reviews and comments but no time to read them.

Informal Indonesian is full of abbreviations, slang, code-mixing, sarcasm and repeated letters, so preprocessing and evaluation have real problems to discuss. A reproducible project with honest comparison is easier to defend. This product reports no accuracy in advance: metrics are whatever the experiments produce on the client's own labelled data.

## Roles and permissions

One client per installation, not multi-tenant. Roles are access control inside one project, enforced on the server by the API and the dashboard. Hiding a menu is never the control.

| Role | Who | Can | Cannot |
| --- | --- | --- | --- |
| **Admin** | The project owner | Everything: data sources, import, anonymisation settings, label classes, users, API keys, model promotion, deleting a data version, backups | Delete the audit log, edit another annotator's label directly |
| **Analyst** | The researcher or the organisation's analyst | Run experiments, compare models, build topic and trend reports, view and export results, adjudicate label disagreements | Manage users and keys, change anonymisation settings, delete data versions |
| **Annotator** | A person who labels texts | Label assigned texts, mark a text as unclear, see their own progress | See other annotators' labels while labelling, see model predictions on their batch, export data |
| **API client** | A program holding an API key | Call prediction endpoints within its rate limit | Anything outside the prediction endpoints |

Promoting a model, changing label classes, deleting a data version and changing anonymisation settings are written to an append-only audit log with who, what, why and when.

## Features

**Data and labelling**
- Import from CSV files, and from official APIs only where the data source's terms of service allow it; the source and licence note are stored with each batch.
- A schema check per file: a text, a timestamp, an optional source and an optional author field. Empty texts, texts under a minimum length and exact duplicates are reported and dropped with counts, never silently.
- Near-duplicate detection (for example copied or bot-posted comments) by normalised hashing, so duplicates cannot land in both train and test.
- Names, handles, phone numbers, emails and links are anonymised before storing; the original is not kept. A failed anonymisation check blocks the batch.
- An annotation interface for manual labelling with a guideline page, a "cannot decide" option and per-annotator progress. Each text is labelled by at least two annotators, and the sampling is blind: annotators do not see each other's labels.
- Inter-annotator agreement (Cohen's kappa for two, Krippendorff's alpha for more) is computed per batch and per class. Disagreements go to an adjudication queue; the final label is the adjudicated one and the raw labels are kept.
- A gold subset labelled by the analyst checks annotator quality and drift over time.

**Indonesian preprocessing**
- Normalisation of slang and abbreviations through a dictionary (for example "gk", "bgt", "yg") that is configuration and versioned, plus repeated-letter collapsing ("baguuus").
- Handling of emoji (mapped to sentiment-bearing tokens, not just dropped), hashtags, mentions and links; negation handling ("tidak bagus") kept intact for the models.
- Case folding, stop-word removal and Sastrawi stemming for the classical models; the IndoBERT path uses its own tokenizer with light cleaning only, because stemming hurts it.
- Language check: texts that are mostly not Indonesian are flagged and excluded from training with a count.

**Modelling and evaluation**
- Comparison models: TF-IDF with logistic regression and with a linear SVM as the classical baselines, then a fine-tuned IndoBERT language model. A majority-class baseline is always reported.
- A fixed, stratified train, validation and test split made once per data version and stored; the test set is touched only for the final report.
- Stratified cross-validation for tuning, macro F1 as the main metric (accuracy alone hides minority classes), plus per-class precision and recall and a confusion matrix.
- Class-imbalance handling by class weights or resampling, applied inside the training fold only.
- Significance tests between models (McNemar on the same test set, and bootstrap confidence intervals for macro F1).
- Per-class error analysis: the most confidently wrong predictions are listed with their texts, so the discussion chapter can name the causes (sarcasm, slang, mixed sentiment).
- Topic modelling over the corpus with a coherence score, and trend analysis of sentiment and topic share over time with a minimum count per period so thin periods are not over-read.

**Serving and dashboard**
- An inference API for single and batch prediction, with a quantised ONNX model on CPU, an input length limit, a batch size limit, and a version tag in every response.
- If the ONNX model cannot load, the API answers with the classical model and says so in the response; it does not fail.
- Dashboard: sentiment distribution, top topics, trends over time with weekly and monthly views, example texts per topic and per sentiment, and a "model health" panel showing the model version and its stored metrics.
- Automatic PDF reports for a chosen period.
- Prediction drift check: when the share of predicted classes in a period moves far from the training distribution, the dashboard flags it so the team can re-label a sample.

**Reproducibility**
- Experiment and data-version tracking, so every number in the thesis can be traced again: data version, split, configuration, library versions, seed and metrics per run.
- Two runs with the same inputs give the same metrics for the classical models, and the IndoBERT run records the seed and the nondeterminism that remains.

**Thesis documentation pack:** the labelling protocol and guideline, agreement results, the experiment design, model comparison tables with confidence intervals, error analysis, and the scripts that produce every chart.

## Benefits

**For the student (thesis author):** an AI project defended with evidence: a fair comparison, measured annotator agreement, analysed errors and repeatable experiments.

**For organisations:** a summary of opinion without reading thousands of comments one by one, with examples behind every chart so a number can be checked against real texts.

## Design reference

A style reference, not a copy. Images are in `../../refrensi-design/`.

- `web/landing-intellora-ai-support.png`: a marketing page on cream with deep green text, a dense big headline, a dark primary button with an arrow and a grey secondary one, a multi-source node diagram converging on one icon, a three-column bar chart and big problem numbers (48h, 73%). Used on the Opinia front page: the headline, the flow from opinion sources to analysis, and the problem numbers.
- `web/dashboard/dashboard-saaslu-crm-sales.png`: a steel-blue sidebar, KPI cards with mini bars, a two-year line chart with Weekly/Monthly/Yearly tabs, a donut of distribution with the total in the middle, and a recent-transactions table. Used on the analysis dashboard: a review-count card, a sentiment trend, a topic-share donut and a recent-reviews table.
- Why two images: the Intellora landing gives a calm tone, not the usual SaaS look, for the public page, while Saaslu is closest to the dense analytics dashboard needed.

## Architecture

```mermaid
flowchart LR
    A["CSV / API"] --> B["Anonymisation"] --> C["Preprocessing"] --> D["Annotation"]
    D --> E["Training<br/>scikit-learn, IndoBERT<br/>MLflow, DVC"]
    E --> F["Inference API<br/>FastAPI + ONNX"]
    F --> G["Dashboard (Streamlit)"]
    F -. "fallback" .-> H["Classical model"]
```

## Tech stack

The users are students running experiments on ordinary laptops and researchers viewing results on a dashboard. The main work is data processing and model training, so the Python ecosystem. The skeleton keeps the core light (scikit-learn, FastAPI, pandas, DuckDB) and puts heavy libraries in optional extras.

| Layer | Technology | Why |
| --- | --- | --- |
| Users and devices | Students and analysts: laptop without a special GPU | Models must train and serve on CPU. |
| Data processing | Python 3.12 with pandas and DuckDB | Fast analysis without a heavy database server. |
| Preprocessing | Sastrawi and own normalisation rules | Indonesian stemming and normalisation. |
| Modelling | scikit-learn and Hugging Face Transformers (IndoBERT), CPU build of PyTorch | Classical baselines and a pre-trained language model. |
| Topics | BERTopic | Topics from sentence representations. |
| Experiments and data | MLflow and DVC | Every result can be traced and repeated. |
| Serving | FastAPI with ONNX Runtime (quantised) | Fast CPU inference. |
| Dashboard | Streamlit with Plotly | An analysis dashboard without building a UI from scratch. |
| Storage | Parquet files and DuckDB | Enough for one project per client. Not multi-tenant. |
| Tooling | uv, pytest, ruff, GitHub Actions | Reproducible environment, tests and lint on every push. |

## Data model

Source, ImportBatch, Document, Annotator, Label, Adjudication, Agreement, DataVersion, Split, Experiment, Model, Metric, Prediction, Topic, TrendReport, ApiKey, AuditLog.

## Key flows

- **Pipeline:** import, schema check, anonymise, deduplicate, preprocess, label (two annotators), adjudicate, fixed split, train, evaluate, select, promote, serve, dashboard. Every stage produces a versioned artefact.
- **Label:** `unassigned`, `labelled once`, `labelled twice`, then `agreed` or `in adjudication`, then `final`.
- **Model:** `trained`, `evaluated`, `candidate`, `promoted` (served), `retired`. Promotion needs an admin and a stored evaluation on the test set.
- **Prediction request:** check API key and limits, preprocess, predict with the promoted model, fall back to the classical model if loading fails, log the version, return.

## Security and reliability

- Personal data is anonymised before storing or training; it is not sent to free-tier AI services.
- A fixed train and test split per data version so no data leaks, with a test that checks it and near-duplicates are kept on one side.
- Models and data are versioned; experiments can be repeated with the same random seed.
- The API requires a key, rate limits, bounds the input and batch size, and never logs raw texts beyond what the retention setting allows.
- Authorisation is checked on the server for every dashboard action; the annotator role cannot see other labels or predictions.
- Secrets live in environment variables; `.env` is not committed.
- Backup of the DuckDB file and the artefact folder with retention, and a restore that is actually tested.

## Testing

Unit tests for preprocessing (slang, repeated letters, emoji, negation); anonymisation tests with names, handles, phone numbers and links; a test that the data split does not leak, including near-duplicates; agreement metrics against hand-computed examples; a reproduction test (two runs, same result); inference performance on CPU; API tests for auth, limits and the fallback path; permission tests for each role; the dashboard against sample data, including an empty period. Reported metrics will be macro F1 with confidence intervals, per-class precision and recall, and the confusion matrix; no figures exist yet and none are claimed.

## Development phases

1. Import, anonymisation and preprocessing.
2. Annotation with agreement, and the comparison models.
3. IndoBERT, full evaluation and error analysis.
4. Topics, trends, API and dashboard.

## Customization

Name, logo and colours; data sources; label classes; the normalisation dictionary; the minimum agreement required; the retention period; the dashboard view; and rate limits, through configuration.

## Status

The project skeleton is installed with passing starter tests, lint and CI: configuration loading with label validation, an API with a health check, and a smoke test of the classical stack (TF-IDF with logistic regression). Features are not implemented yet, and no model has been trained or measured.

## Getting started

### Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)

### Install and run the tests

```bash
git clone https://github.com/Rizky28eka/opinia.git
cd opinia
uv sync
cp .env.example .env
uv run pytest
uv run ruff check .
uv run uvicorn opinia.api:app --port 8000    # health check: http://127.0.0.1:8000/health
```

### Optional extras

The core install is light. Heavy libraries are optional and are not needed for the skeleton tests:

```bash
uv sync --extra transformers   # Hugging Face Transformers, datasets, accelerate (IndoBERT)
uv sync --extra onnx           # ONNX Runtime and Optimum
uv sync --extra topics         # BERTopic
uv sync --extra dashboard      # Streamlit, Plotly
uv sync --extra tracking       # MLflow, DVC
```

IndoBERT needs the CPU build of PyTorch, for example `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`, and the model weights are downloaded on first use. None of the extras, PyTorch or IndoBERT has been installed or tested in the skeleton.

### Deployment

Containerisation is done by hand on the VPS by the owner and is not part of this repository.

## Author

**Rizky Eka Haryadi**  
[GitHub](https://github.com/Rizky28eka) · [LinkedIn](https://www.linkedin.com/in/rizky28eka/) · [Portfolio](https://heyeka.io)
