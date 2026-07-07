# FPmL — Fantasy Premier League Machine Learning Optimiser

An end-to-end data science pipeline that predicts Fantasy Premier League player scores using ensemble machine learning and allocates weekly transfers using integer linear programming, simulating a complete 38-gameweek season.

## Overview

FPmL approaches FPL as a constrained optimisation problem. Machine learning models trained on two seasons of historical per-match player data generate gameweek point predictions; those predictions feed into an ILP solver that selects the optimal squad under real FPL constraints (budget, position limits, club limits). The system then simulates the full 2021/22 season — including automated transfers and chip usage — comparing six model configurations against a naive baseline.

## Pipeline

```
FBRef (web scrape)  ──┐
                      ├─► creating_dataset.ipynb ─► feature matrix (179 features/row)
FPL historical data ──┘              │
                                     ├─► modelling.ipynb ─► trained models (.pkl)
                                     │         │
                                     │         ├─► feature_analysis.ipynb
                                     │         └─► model_analysis.ipynb
                                     │
                                     └─► FPmL.ipynb ─► ILP optimisation ─► season simulation
```

## Data Sources

| Source | Content | Role |
|---|---|---|
| [FBRef](https://fbref.com) via [ScraperFC](https://github.com/oseymour/ScraperFC) | Per-match player stats: xG, xAG, SCA, GCA, passes, tackles, blocks, etc. | Advanced football statistics |
| [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) | Gameweek FPL stats, player prices, transfers, bonus points | FPL features + prediction target |

## Feature Engineering (`creating_dataset.ipynb`)

FBRef and FPL data share no common player or fixture key. The joining strategy uses a custom **fixture ID** (home team ID + away team ID concatenation) to align match records across sources, with a separately maintained player ID crosswalk.

A **time-series feature matrix** is then constructed: for every gameweek row, the model receives the player's statistics from the preceding 4 matches as separate feature groups (`1_*` through `4_*`). This produces **179 features per training example**, capturing recent form across FPL-native and FBRef-derived statistics.

Key engineering decisions:
- **Double/triple gameweek handling** — match numbering is sequential per player rather than per gameweek, so double gameweeks produce two separate training rows rather than collapsed or dropped data
- **Missing prior matches** padded with zero-vectors to preserve dataset completeness for players early in the season
- Player position encoded numerically; team strength encoded via FPL's opponent difficulty rating

## Models (`modelling.ipynb`)

Two ensemble regressors, each tuned with three hyperparameter search strategies — **six models in total**:

| Model | Grid Search CV | Random Search CV | Feature-Selection Tuned |
|---|:---:|:---:|:---:|
| Random Forest | ✓ | ✓ | ✓ |
| XGBoost | ✓ | ✓ | ✓ |

All models are trained on 2020/21 season data and evaluated on the held-out 2021/22 season. A naive baseline (previous gameweek's points as the prediction) is also tracked throughout the simulation.

> **Note:** Random Forest model files (210–350 MB each) exceed GitHub's file size limit and are excluded from this repository. Regenerate them by running `modelling.ipynb`.

## Optimisation & Simulation (`FPmL.ipynb`)

### Initial Team Selection (Integer Linear Programming)

Player selection is formulated as a binary ILP problem using [PuLP](https://coin-or.github.io/pulp/) with the CBC solver:

- **Decision variables:** binary indicator per player (selected / not selected)
- **Objective:** maximise the sum of predicted points across selected outfield players
- **Constraints:**
  - Total squad cost ≤ remaining budget
  - Max 3 players from any single club
  - Position quotas: 1 GK, 4 DEF, 4 MID, 2 FWD (starting XI)

### Gameweek-by-Gameweek Simulation

For each of the 38 gameweeks, the system:

1. Identifies the starting XI player with the **lowest predicted rank** in their position
2. Finds the best affordable replacement not already in the squad, respecting the 3-per-club rule
3. Executes the transfer and updates the available budget

**Chip logic:**

| Chip | Trigger |
|---|---|
| Wildcard | Squad coherence drops below 7 available players — re-runs full ILP against total remaining squad value |
| Free Hit | Wildcard already used and coherence drops again — temporary full-squad replacement for one week |
| Triple Captain | Captain's predicted score > 7 and no chip already active |
| Bench Boost | All 4 bench slots populated and no chip already active |

The simulation runs independently for all 6 model variants and the baseline, enabling a direct comparison of total points accumulated across a full season.

## Feature Analysis (`feature_analysis.ipynb`)

Compares feature importances across model variants to identify which statistics (FPL-native vs FBRef-derived) are most predictive of gameweek points.

## Model Analysis (`model_analysis.ipynb`)

Evaluates predictive accuracy (RMSE, MAE, R²) on held-out 2021/22 data and compares cumulative simulated season scores across all 7 strategies (6 models + baseline).

## Project Structure

```
FPmL/
├── fbref_season_retriever.ipynb    # FBRef web scraper using ScraperFC
├── creating_dataset.ipynb          # Fixture alignment, data merging, time-series feature engineering
├── modelling.ipynb                 # Model training, cross-validation, hyperparameter tuning
├── feature_analysis.ipynb          # Feature importance comparison across models
├── model_analysis.ipynb            # Predictive accuracy evaluation and season score comparison
├── FPmL.ipynb                      # ILP team selection + full 38-gameweek season simulation
├── requirements.txt
└── data/
    ├── FBRef/                      # Scraped FBRef match data — generated by fbref_season_retriever.ipynb
    ├── FPL_Data/                   # FPL historical data — see setup instructions below
    └── data_fpml/
        ├── ML models/              # Serialised models (.pkl) — XGBoost included; RF excluded (>100MB)
        ├── seasons_data/           # Per-season merged datasets (pre-feature-engineering)
        └── *.csv                   # Final ML-ready feature matrices
```

## Setup

```bash
git clone git@github.com:jckstllrd/FPmL.git
cd FPmL

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**FPL historical data** is not included in this repository. Clone [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) and place the contents in `data/FPL_Data/`.

## Running the Project

Run notebooks in this order:

1. `fbref_season_retriever.ipynb` — scrape FBRef data *(slow; scraped output already included in `data/FBRef/`)*
2. `creating_dataset.ipynb` — build the feature matrix from raw data
3. `modelling.ipynb` — train and serialise models
4. `feature_analysis.ipynb` / `model_analysis.ipynb` — analyse model performance
5. `FPmL.ipynb` — run the season simulation and compare strategies
