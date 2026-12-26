# PawPulse — 90-second demo video script (limit ≤3 min; target 90s)

Format: screen recording of the live demo (phone frame, 390px) + voiceover. First 10 seconds must hook — score on screen immediately, no logo intro.

| Time | Visual | Voiceover / on-screen text |
|---|---|---|
| 0:00–0:10 | Demo already open, score **52/100** visible. Tap Predict. | "This cat post scores 52 out of 100. PawPulse tells shelters how shareable a pet post is — before they waste it." |
| 0:10–0:25 | Scroll inputs: cat → dog, funny → rescue story, close-up on. Score jumps. | "Change what's controllable — rescue story, face close-up in the first frame — and the model rescores instantly, in the browser. No server, no upload." |
| 0:25–0:40 | Change posting hour 08 → score drops; point at "Best post: 19:00". | "It also finds the best posting hour by scoring this exact post at every hour. Not a hard-coded rule — the same model." |
| 0:40–0:55 | Point at routing line: "2 days of food left — URGENT, route first". Change food days 2 → 9, priority flips. | "And donations route to the shelter with the fewest days of food left. Urgency is a transparent rule, so it can't be gamed by posting more." |
| 0:55–1:10 | Cut to Notebook: metrics table (baseline 8.24 → Ridge 3.79 MAE), error-analysis cell. | "Under the hood: Ridge regression versus a mean baseline and gradient boosting, 5-fold CV, held-out test, error analysis — all in the public Notebook." |
| 1:10–1:22 | Back to demo; zoom the honesty banner: "100% synthetic data". | "Honest box: training data is 100% synthetic — no scraping, no fake claims. Next step is consented data from partner shelters." |
| 1:22–1:30 | Full demo, headline + score. End card: demo URL + Notebook URL. | "Static page, in-browser model: about twelve cents per thousand users. PawPulse — turn pet moments into shelter meals." |

## Production notes
- Record at phone width so judges see exactly what a rescuer sees; keep the score in frame the whole time.
- Pre-set inputs before recording (cat / funny / 1,200 followers / 19:00 / close-up on / 2 food days = 52/100, RM63 illustrative, URGENT) so every tap lands on a rehearsed number.
- Verify each on-screen number against the current `model.json` right before recording — if the model is retrained, re-check the script's 52/100.
- Captions burned in; voiceover ≤150 words total above (~90s at natural pace).
- Do not show any real payment, wallet, or account screens. Test mode only.
