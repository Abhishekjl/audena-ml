# Audena ML Homework — Hesitation / Uncertainty Detection

## Task

**C) Conversation Signal Detection** — Binary classification: does this utterance contain a hesitation or uncertainty signal?

```
Input : {"transcript": "I'm not sure this is the right time for me.", ...}
Output: {"prediction": "hesitation_detected", "confidence": 0.89}
```

---

## Dataset

**GoEmotions** (Google Research, 2020) — 58,263 Reddit comments labeled by human raters across 28 emotions.

**Label mapping** (no hand-crafted rules — sourced from human annotation):
- `hesitation = 1` → utterance carries `confusion` (idx 6) or `nervousness` (idx 19)
- `hesitation = 0` → everything else

These two emotions directly capture the linguistic signal of hesitation relevant to a voice AI post-call system.

**Class distribution after mapping:**
| Split | Total | hesitation=1 | hesitation=0 |
|-------|-------|--------------|--------------|
| Train (80%) | 43,397 | 3.5% | 96.5% |
| Val  (20%)  | 10,850 | 3.5% | 96.5% |

**Assumptions & Limitations:**
- GoEmotions is Reddit text, not spoken-word transcripts — there will be domain shift when applied to real call transcripts.
- `confusion` and `nervousness` are proxies for hesitation; they do not cover all linguistic forms (e.g., long pauses, filler words — unavailable in text).
- The 3.5% positive rate reflects this dataset's distribution; real call data may differ.
- Class imbalance handled via `class_weight='balanced'` in all classifiers.

---

## How to Run

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Download data
python data/download_data.py

# 3. Train all models
python src/train.py

# 4. Evaluate
python src/evaluate.py

# 5. Inference
python predict.py sample_input.json
# or inline JSON:
python predict.py '{"transcript": "I am not sure this is right for me.", "call_duration_sec": 90, "language": "en"}'

# Switch to fast TF-IDF backend (vs default embedding backend):
MODEL_BACKEND=tfidf python predict.py sample_input.json
```

---

## Models

Three models trained in increasing semantic complexity:

| # | Model | Features | Rationale |
|---|-------|----------|-----------|
| M1 | Logistic Regression | TF-IDF (1–2 grams, 15k vocab) | Fast, interpretable, strong linear baseline |
| M2 | LinearSVC (calibrated) | TF-IDF | Often outperforms LR on text tasks |
| M3 | Logistic Regression | MiniLM-L6 sentence embeddings (384-dim) | Captures paraphrase and semantic similarity |

All use `class_weight='balanced'` to handle the 3.5% positive rate. LinearSVC is wrapped in `CalibratedClassifierCV` to produce probabilities.

---

## Evaluation Results

| Model | ROC-AUC | PR-AUC | Hesitation F1 | TP | FP | FN |
|-------|---------|--------|---------------|----|----|----|
| M1: LogReg + TF-IDF | **0.862** | **0.319** | **0.32** | 224 | 812 | 152 |
| M2: LinearSVC + TF-IDF | 0.835 | 0.297 | 0.09 | 19 | 12 | 357 |
| M3: LogReg + MiniLM | 0.835 | 0.181 | 0.18 | 277 | 2421 | 99 |

**Why ROC-AUC and PR-AUC?**
Accuracy is misleading at 3.5% positive rate (a model that always predicts 0 gets 96.5% accuracy). PR-AUC is the primary metric for imbalanced classification — it penalizes both precision failures (too many false alarms) and recall failures (missed hesitations).

**Model choice: M1 (LogReg + TF-IDF) ships.**

M1 achieves the best ROC-AUC and PR-AUC. Despite its lower precision (0.22), its recall (0.60) is production-relevant — missing hesitation is worse than a false alarm in a routing context. M2 is too conservative (recall 0.05 — misses almost everything). M3 overfires (2421 false positives), inflating noise. M1's simplicity also means <1ms inference latency vs ~80ms for embedding encoding on CPU.

**Error analysis — notable failure patterns:**

*False Positives (predicted hesitation, not actual):*
- `"right now! what should i do!?"` — exclamatory urgency, not hesitation, but contains uncertainty marker words
- `"thanks i was worried that i might die alone"` — anxiety, not call-context hesitation

*False Negatives (missed hesitation):*
- Sarcastic/rhetorical questions: `"nope. love them. what do you find gross?"` — flat tone, no surface uncertainty markers
- Indirect uncertainty: `"sounds like fun, actually?"` — rising intonation implied by `?` but not explicit

**Root cause:** the model conflates surface-level uncertainty vocabulary with actual hesitation. Reddit idioms don't transfer cleanly to call transcript language.

---

## Production Thinking

### Monitoring
- Track daily prediction rate (% `hesitation_detected`). A sudden spike or drop signals distribution shift or a model regression.
- Log per-request confidence scores. A drift toward 0.5 (low confidence) indicates the model is encountering out-of-distribution inputs.
- Track downstream outcome: if `hesitation_detected` calls receive human follow-up, measure whether agents agree with the flag. This is your ground-truth feedback loop.

### Expected Failure Modes
- **Domain drift**: GoEmotions is Reddit text; real call transcripts use different vocabulary, formality level, and structure.
- **Short utterances**: Single-word or fragment responses (`"maybe"`, `"I guess"`) have low TF-IDF signal.
- **Language drift**: New product terminology or regional speech patterns not seen in training.
- **Label noise**: `confusion` in GoEmotions covers intellectual confusion ("I'm confused about this topic"), not only purchase hesitation.

### Latency / Cost
| Backend | Latency (CPU) | When to use |
|---------|---------------|-------------|
| TF-IDF + LogReg | ~1ms | Real-time, high-volume |
| MiniLM embedding | ~80ms | Post-call batch, quality-sensitive |

For real-time voice AI (mid-call intervention), TF-IDF backend. For post-call analytics, embedding backend.

### Retraining Strategy
1. Collect call transcripts + agent-labeled hesitation flags as ground truth.
2. Retrain weekly on accumulated labeled data (replace silver GoEmotions labels with real call data progressively).
3. Run shadow mode: new model runs in parallel, compare predictions vs current model before promoting.
4. Automate regression guard: if PR-AUC on held-out call data drops >5% from prior version, block promotion.

### What to Add Next
- **Speaker-turn features**: position of utterance in call (early hesitation vs late), prior agent message type
- **Call metadata**: `call_duration_sec`, number of transfers, `language` — simple features with high signal
- **Calibration**: Platt scaling to tighten confidence scores (currently confidence of 0.89 should be validated against actual precision at that threshold)
- **Threshold tuning**: Lower threshold to 0.35 to increase recall if downstream cost of missed hesitation is high

### When to prefer a simpler model
If a domain-adapted model (fine-tuned on actual call transcripts) raises PR-AUC from 0.32 to 0.55, ship it. But if the lift is <5 points — keep M1: it's faster to serve, cheaper to debug, easier to explain to stakeholders, and has no GPU dependency.

---

## Where the System Might Fail

1. **Sarcasm and irony** — "Oh sure, I'm *totally* sure about this" reads as confident; model flags it as hesitation.
2. **Domain mismatch** — Reddit idioms ≠ B2B sales call language.
3. **Short inputs** — `"maybe"` alone is ambiguous without conversational context.
4. **Multi-language calls** — model is English-only; non-English transcripts will produce garbage predictions.

---

## What I Would Improve With More Time

- Fine-tune a small BERT/DistilBERT on actual labeled call transcripts (10k+ examples).
- Add a context window: feed the last 2–3 turns instead of just the current utterance.
- Build a calibration curve and tune the decision threshold per business objective (maximize recall vs precision).
- Containerize with Docker for reproducible deployment.
- Add a `/health` and `/metrics` endpoint to the inference API for production observability.
