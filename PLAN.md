# PawPulse — AI Fur Good plan

## Rubric
Video screens Top100; DS30 Impact30 UX20 Cost10 Writeup10. Prizes $20k/10k/5k + Budget/Community/Premium $5k each. Deadline 2027-02-28. Need live demo + public Notebook + ≤3min video + cost/1000 users. No scraping PetFinder.

## Differentiation
Most entries: generic donation page / pet matching. PawPulse: predict shareability of pet moment -> best posting time -> route micro-donation by shelter urgency (food days left). Targets Budget Deployment Award (static+tiny model $0.12/1000) + main track.

## Prototype
index.html live demo: input pet type/emotion/followers -> shareability score, expected RM, routing. Mobile tested needed.

## Next
1. Synthetic dataset + sklearn model Notebook (validation, baseline, error analysis)
2. Deploy GitHub Pages
3. 90s demo video, first 10s hook
4. Identity verification before submit (owner)
5. Writeup ≤1500 words

## Progress 2026-12-26
- synthetic.csv regenerated: 2000 rows, 9 cols, seed 42 (old 499-row file was ~all clipped at 100, unusable). 100% synthetic, labelled everywhere.
- pawpulse_model.ipynb executed end-to-end (0 errors): baseline/Ridge/GBM, 5-fold CV, held-out test, error analysis, export parity assert.
- Ridge test MAE 3.787 / RMSE 4.823 / R2 0.7837; baseline MAE 8.236; GBM MAE 4.223.
- model.json exported; coefficients inlined into index.html by train_model.py; JS==Python predictions verified.
- index.html rebuilt mobile-first; screenshots/mobile-390.png + desktop-1280.png self-tested.
- DEPLOY.md (Pages steps + cost/1000), WRITEUP.md (779 words), VIDEO_SCRIPT_90s.md done.
- NOT published: no public repo, no Pages, no Kaggle upload. Awaiting owner approval + identity verification.
