# PawPulse — deployment prep (NOT published yet)

Status: local only. Nothing has been pushed, no public repo created, no Pages site enabled.
Publishing needs the owner's explicit go-ahead (public repo + identity verification for Kaggle).

## What ships
| File | Purpose |
|---|---|
| `index.html` | Static demo, 8,617 bytes (~3.8 KB gzipped). Model coefficients inlined, so it works from `file://` too — no fetch/CORS. |
| `model.json` | Exported Ridge coefficients + feature spec (source of truth; `train_model.py` syncs it into `index.html`). |
| `pawpulse_model.ipynb` | Public Notebook: synthetic-data generation, validation, baseline, error analysis, export. Self-contained (generates data inline if `synthetic.csv` is absent). |
| `train_model.py` | Reproduce everything: `python train_model.py --generate` |
| `synthetic.csv` | 2,000 synthetic rows, seed 42. 100% synthetic — no Petfinder/platform data, no scraping. |
| `metrics.json` | CV/test metrics + error analysis from the last training run. |
| `WRITEUP.md` / `VIDEO_SCRIPT_90s.md` | Submission writeup draft and 90-second video script. |
| `screenshots/` | Mobile 390px + desktop 1280px self-test screenshots. |

## GitHub Pages steps (when owner approves publishing)
1. Create a **public** repo, e.g. `pawpulse` (owner account; do not reuse a private work repo).
2. Push only the files above. **Never** push tokens, `.env`, wallet/KYC material, or personal data — there is none in this folder, keep it that way.
3. Repo → Settings → Pages → Source: *Deploy from a branch* → `main` / root (`/`) → Save.
4. Wait ~1 min; site appears at `https://<owner>.github.io/pawpulse/`.
5. Verify on a real phone: score renders on load (default 52/100), Predict works, no horizontal scroll at 390px.
6. Put that URL in the Kaggle writeup as the live demo; upload `pawpulse_model.ipynb` as the public Notebook (it runs standalone on Kaggle — sklearn/pandas/matplotlib preinstalled).
7. Re-verify GitHub Pages free-tier limits and Kaggle's current rules/deadline at submission time; do not rely on this file for either.

## Updating the model after deploy
```bash
pip install -r requirements.txt
python train_model.py --generate   # regenerates data, model.json, metrics.json, syncs index.html
git add -A && git commit -m "retrain" && git push
```
Pages redeploys automatically. Cache-bust by hard-refresh when checking.

## Cost per 1,000 users (bottom-up, assumptions stated)
Measured: `index.html` 8,617 B, ~3,770 B gzipped. Inference runs in the visitor's browser.

| Item | Assumption | Cost / 1,000 users |
|---|---|---|
| Hosting (GitHub Pages) | Free tier; static only | $0 |
| Inference | In-browser Ridge, 11 coefficients | $0 |
| Bandwidth | 3 pageviews/user × 3.8 KB ≈ 11 MB per 1,000 users; even at a paid-CDN rate of $0.085/GB that is ≈ $0.001 | ~$0.001 |
| Custom domain (optional) | ~$12/year amortised over 10,000 users/month = 120,000/year → $12 / 120 ≈ $0.10 per 1,000 | $0.10 |
| **Total, fully loaded** | with optional domain, rounded up with headroom | **≈ $0.12 / 1,000 users** |
| **Total, marginal** | no domain, free hosting | **≈ $0.001 / 1,000 users** |

Excluded and stated openly: payment-processor fees on real donations (charged by the processor, not by PawPulse), shelter verification labour, and any future real-data collection. Prices/limits above are planning assumptions — re-check at submission.

## Pre-submit checklist
- [ ] Owner approves public repo + Pages (not done)
- [ ] Kaggle identity verification by owner (not done)
- [ ] Live demo URL verified on phone after deploy
- [ ] Notebook public on Kaggle, runs top-to-bottom
- [ ] ≤3 min video uploaded (script: `VIDEO_SCRIPT_90s.md`, target 90s)
- [ ] Writeup ≤1,500 words with demo + Notebook links (`WRITEUP.md` draft)
- [ ] Synthetic-data honesty statement kept in demo, Notebook, writeup, and video
