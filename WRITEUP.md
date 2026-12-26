# PawPulse — Turn Pet Moments Into Shelter Meals (writeup draft)

> Draft for AI Fur Good. Links to fill after owner-approved publishing:
> Live demo: `https://<owner>.github.io/pawpulse/` · Notebook: `<Kaggle notebook URL>` · Video: `<URL>`

## The problem
Shelters don't lack cute pets; they lack reach at the moment it matters. A rescue post published at the wrong hour with a weak first frame disappears, while another shelter runs out of food two days later. Donation pages treat every post and every shelter the same. PawPulse doesn't.

## What PawPulse does
1. **Predict shareability** of a pet post from controllable choices: pet type, caption emotion, follower count, posting hour, face close-up, caption length, video length.
2. **Pick the best posting hour** by scoring the same post at every hour with the same model — no hard-coded "post at 7pm" rule.
3. **Route micro-donations by urgency**: the shelter with the fewest days of food left gets routed first. Urgency is a transparent rule, deliberately not learned, so it can't be gamed by posting volume.

Try it: the live demo is a single static page. Change the inputs and the score, best hour, illustrative donation estimate, and routing update instantly — inference runs in your browser.

## Data science — with an honesty box
**All training data is synthetic.** No Petfinder data, no platform data, nothing scraped. We generated 2,000 synthetic posts (seed 42) from stated assumptions: evening/lunch posting peaks, face close-ups helping rescue stories, ~14-word captions and ~18-second videos as sweet spots, diminishing returns to follower count, Gaussian noise σ=5. The public Notebook shows the generator, the assumptions table, and every validation step.

Features are engineered to be interpretable (Gaussian peak/sweet-spot bumps, log-followers, two interactions) — 11 features total. We compared three models with 5-fold cross-validation plus a held-out 20% test set:

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Mean baseline | 8.02 ± 0.32 | 8.24 | 10.39 | −0.00 |
| **Ridge (shipped)** | **3.98 ± 0.09** | **3.79** | **4.82** | **0.78** |
| HistGradientBoosting | 4.45 ± 0.14 | 4.22 | 5.35 | 0.73 |

Ridge wins here because the synthetic truth is linear in the engineered features — we say so in the Notebook rather than dressing it up as a discovery. Ridge is also the right shipping choice: its coefficients export exactly to JSON, so the demo needs no server. Error analysis (held-out): MAE ≈ 3.8 for every emotion, 4.0 for cats vs 3.4 for dogs, 69.5% of predictions within 5 points, 97.5% within 10; residual std 4.82 ≈ the generator's noise σ=5, i.e. the model is at the synthetic noise floor. The >50k-follower bucket contains only a handful of rows, so its MAE is unstable — flagged in the Notebook, not hidden.

**What these numbers do not mean:** they measure recovery of our own assumptions, not real-world performance. The next step is consented post/donation logs from 2–3 partner shelters, refitting, and only then reporting real metrics. The expected-donation figure in the demo (reach × 0.8% × RM8) is likewise a labelled illustrative assumption, not a model output.

## Impact
For a small shelter, the difference between a post that travels and one that doesn't is meals. PawPulse gives rescuers three concrete, free decisions — *how shareable is this, when do I post it, and who needs the money today* — in one screen, on a phone, with no account and no upload. The urgency routing targets the failure mode generic donation pages ignore: money arriving where it's photogenic instead of where food runs out first.

## UX
Mobile-first single page (self-tested at 390px and 1280px): headline, live score with top contributing factors, best hour, routing — all above the fold on a phone. Every number explains itself; the synthetic-data disclaimer is on the demo itself, not buried in fine print.

## Cost — built for the Budget Deployment Award
Static hosting + in-browser inference. The page is 8.6 KB (~3.8 KB gzipped); there is no server, no database, no per-request ML cost.

- Hosting (GitHub Pages free tier): $0 · Inference (browser): $0
- Bandwidth: ~11 MB per 1,000 users ≈ $0.001 even at paid-CDN rates
- Optional custom domain (~$12/yr over 10k users/month): ≈ $0.10 per 1,000 users
- **Fully loaded ≈ $0.12 per 1,000 users; marginal ≈ $0.001 per 1,000 users**

Excluded openly: payment-processor fees on real donations and shelter-verification labour. Anti-abuse for production: shelter verification, duplicate-image hashing, rate limits.

## Limitations & roadmap
Synthetic data (above); `closeup` is a manual flag until a tiny on-device image model sets it; donation math is illustrative; routing is rule-based by design. Roadmap: partner-shelter data → refit → real MAE; automatic close-up detection; verified-shelter registry.

*Reproduce everything: `python train_model.py --generate` regenerates the data, metrics, `model.json`, and syncs coefficients into the demo.*
