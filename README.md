# NBA Game Outcome Predictor

A machine learning system that predicts NBA game outcomes using rolling advanced statistics and Elo ratings.

## Overview

This project scrapes game-level data from Basketball Reference, engineers features from rolling statistics across multiple time windows, and trains classification models to predict game winners. The system achieves **65% overall accuracy** and **78% accuracy on high-confidence predictions**.

## Features

- **Data Pipeline:** Automated scraping of advanced game logs from Basketball Reference
- **Elo Rating System:** Dynamic team strength ratings updated after each game
- **Multi-Window Features:** Rolling statistics over 5, 10, 15, 20, 25, and 30 game windows
- **Model Comparison:** Logistic Regression, Random Forest, and Gradient Boosting
- **Confidence Calibration:** Higher confidence predictions are more accurate
- **Web Application:** Real-time predictions dashboard (optional)

## Project Structure

```
nba_game_predictor/
├── nba_game_predictor.ipynb    # Main analysis notebook
├── nba_model.pkl               # Trained model (generated)
├── nba_games_featured.csv      # Feature dataset (generated)
├── nba_raw_games.csv           # Raw scraped data (generated)
├── prediction_results_2026.csv # Test set results (generated)
├── prediction_results_2026.png # Visualization (generated)
├── preliminary_report.md       # Project report
├── backend/                    # FastAPI backend (optional)
└── frontend/                   # React frontend (optional)
```

## Quick Start

### Requirements

```bash
pip install requests beautifulsoup4 pandas numpy scikit-learn matplotlib seaborn lxml
```

### Run the Notebook

1. Open `nba_game_predictor.ipynb` in Jupyter
2. Run all cells to:
   - Scrape data (or load from cache)
   - Engineer features
   - Train and evaluate models
   - Generate predictions for today's games

### Using the Trained Model

```python
import pickle

# Load model
with open('nba_model.pkl', 'rb') as f:
    package = pickle.load(f)

model = package['model']
features = package['features']
elo_ratings = package['elo_ratings']
```

## Methodology

### Data Collection

- **Source:** Basketball Reference advanced game logs
- **Seasons:** 2017-18 through 2025-26
- **Games:** 20,606 team-game records (10,303 matchups)

### Feature Engineering

| Feature | Description |
|---------|-------------|
| `net_rtg` | Net Rating (Offensive - Defensive) |
| `ortg` | Offensive Rating (points per 100 possessions) |
| `drtg` | Defensive Rating (points allowed per 100 possessions) |
| `efg_pct` | Effective Field Goal Percentage |
| `team_tov_pct` | Turnover Rate |
| `win` | Rolling win percentage |
| `elo` | Dynamic Elo rating |
| `rest_days` | Days since last game |

Features are calculated as **differentials** (home - away) across multiple rolling windows.

### Elo Rating System

- Initial rating: 1500
- K-factor: 20
- Home advantage: +100 points
- Updated after each game based on outcome and opponent strength

### Model Training

- **Train/Test Split:** 2018-2025 (train) / 2026 (test)
- **Cross-Validation:** TimeSeriesSplit with 5 folds
- **Best Model:** Logistic Regression (L1 regularization, MinMaxScaler)

## Results

### Overall Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 64.8% |
| Test AUC-ROC | 0.695 |
| Brier Score | 0.221 |

### Accuracy by Confidence

| Threshold | Games | Accuracy |
|-----------|-------|----------|
| 50%+ | 736 | 64.8% |
| 60%+ | 507 | 69.8% |
| 70%+ | 305 | 73.1% |
| 80%+ | 139 | 78.4% |

## Web Application (Optional)

The project includes a full-stack web application for real-time predictions.

### Backend (FastAPI)

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Frontend (React)

```bash
cd frontend
npm install
npm run dev
```

### Docker

```bash
docker-compose up
```

- Backend: http://localhost:8000
- Frontend: http://localhost:3000

## Configuration

Create a `.env` file in the backend directory:

```env
ODDS_API_KEY=your_api_key_here  # Optional: for live betting odds
DATABASE_URL=sqlite:///./nba_predictions.db
```

## License

This project is for educational purposes.

## Acknowledgments

- [Basketball Reference](https://www.basketball-reference.com/) for game data
- [FiveThirtyEight](https://fivethirtyeight.com/) for Elo methodology inspiration
- [The Odds API](https://the-odds-api.com/) for betting odds (optional)
