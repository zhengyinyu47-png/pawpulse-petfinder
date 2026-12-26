# PawPulse — Turn Pet Moments Into Shelter Meals

Predict how shareable a shelter pet post is, find its best posting hour with the same model, and route micro-donations to the shelter with the fewest days of food left.

- **Live demo:** https://zhengyinyu47-png.github.io/pawpulse-petfinder/
- **Notebook:** `pawpulse_model.ipynb` (synthetic-data generation, validation, error analysis, export)
- **Honesty box:** training data is 100% synthetic — no scraping, no fake real-world claims. See `WRITEUP.md`.
- **Cost:** static page + in-browser inference, ≈ $0.12 per 1,000 users fully loaded.

Reproduce: `python train_model.py --generate`

Built for Kaggle PetFinder AI Fur Good.
