# Data

`online_shoppers_intention.csv` is the **Online Shoppers Purchasing Intention Dataset** from the UCI Machine Learning Repository, unmodified.

* Page: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
* DOI: https://doi.org/10.24432/C5F88Q
* License: Creative Commons Attribution 4.0 International (CC BY 4.0)
* 12,330 rows × 18 columns; 1,908 sessions with `Revenue = TRUE`; no missing values
* SHA-256 of this copy: `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`

Citation:

> Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908.

Cleaning (dropping 125 exact duplicates and adding engineered features) happens in code, in `src/data.py`; this file is never edited.
