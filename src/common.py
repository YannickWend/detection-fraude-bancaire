"""Constantes partagees par tout le projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FRACTION = 0.30

# Etats US + DC : tout autre code non vide = transaction a l'etranger
US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
    "VA", "WA", "WV", "WI", "WY", "DC",
}

# Hyperparametres communs aux deux bibliotheques
PARAMS = dict(max_depth=6, learning_rate=0.1, n_iter=100, min_leaf=20, max_bins=255)
