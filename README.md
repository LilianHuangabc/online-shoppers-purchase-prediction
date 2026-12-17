# Predicting Purchases from E-commerce Browsing Sessions

Yuzhou (Lilian) Huang and Mingxi Xiao. Data Bootcamp, NYU Stern, Fall 2026.

This is our final project on predicting whether an online shopping session ends in a purchase, using the UCI Online Shoppers Purchasing Intention dataset. We compare several classification models and ensembles, with and without the `PageValues` variable, and use a profit curve to decide which visitors to target.

The full write-up is [`docs/writeup.pdf`](docs/writeup.pdf). The code is in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (data cleaning, exploration and feature engineering) and [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb) (models and results), with helper functions in `src/`, figures in `figures/` and result tables in `results/`.

To rerun everything: `pip install -r requirements.txt`, then execute the two notebooks in order (seed 42; Python 3.13, scikit-learn 1.7).
