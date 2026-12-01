# Build log

A short record of the decisions I made while building codemix-nlu, and why, including what went wrong. The README
has the results.

## Decisions

- **Licence:** Apache 2.0 for the code. The paired Hinglish set is CC BY 4.0, because it is built from MASSIVE
  (CC BY 4.0).
- **Where things run:** training and tuning on a Kaggle T4 (one unattended script, `scripts/kaggle_all.py`, which
  uploads each run to Hugging Face as it finishes and skips finished runs on restart). Everything else (data
  analysis, simple models, every result table, calibration, int8 export, the transfer test) runs on GitHub Actions
  on every push, from the saved predictions. Nothing heavy runs on my laptop.
- **Backbone:** `l3cube-pune/hing-mbert`, not `hing-bert` as first planned: hing-bert's vocabulary has only 70
  Devanagari tokens, so it can't read the Devanagari training data. MuRIL was trained as the comparison.
- **Paired test set, not a separate Hinglish dataset:** every Hinglish sentence keeps the exact labels of a MASSIVE
  Hindi sentence, so a difference in accuracy comes from how the request is written: script, word choice and mixing,
  and in 59 of 560 rows changed content (marked by one AI pass). Without those rows the drop is 34.1 instead of
  33.7.
- **Who wrote the Hinglish:** an AI model (Claude) drafted all 952 sentences; I chose this to finish in time. Every
  row is checked automatically (same slot types as the Hindi), and a random 100 were checked again, also by AI
  (4 corrected). Because it is not human-written, I added a transfer test on Google's human-written Hinglish-TOP;
  the served model scores 85.3% there. On the same intents in my set it scores 85.4%, but that is only 130 requests
  (range 79.2–91.5); on all 560 it scores 83.2%. So there is no sign that my set flatters the model.
- **One change at a time:** five training recipes, each adding one thing. `train.py` refuses a run that changes
  more than one setting from the main run.
- **Tuning only on dev:** Optuna's score is the mean of intent accuracy and slot F1 on the Devanagari dev set and
  the 392-sentence Hinglish dev set. The test sets are only scored at the end.
- **Paired bootstrap** for every range: one resample of sentence ids is used for every model and both scripts, so
  differences between them get honest, narrow ranges.
- **Serving inside deferral-curve:** Render's free hours cover one always-on service, so the int8 model runs in
  deferral-curve's existing 512 MB container (onnxruntime + tokenizers, no PyTorch) instead of a second server.

## Things that went wrong, and what I changed

- **The LightGBM baseline collapsed, and my first fix was wrong.** It first scored 1.8% (guessing one intent). I
  blamed 3,000 sparse columns, compressed them to 200, saw 98% on its own training data and called it fixed. It
  wasn't: on Nov 20 and again on Dec 1 it collapsed to the same 5.4% on some CI runs, and on the same commit
  another run got 98.4%. It was numerically unstable and depended on the machine. CI printed the 5.4% but nothing
  failed, so the broken report was published. Now the model has two brakes, must learn with 3 seeds, a collapse
  stops the run, and `scripts/check_expected.py` compares every key number with the README before any upload.
- **Per-channel int8 quantization broke the model** (Hinglish accuracy 1.6%) and CI uploaded it before I noticed.
  I reverted it and added a gate: the export fails, and nothing is uploaded, if int8 loses more than 10 points.
- **The live page first answered "calendar_query" for everything**, while the same model scored 83% in CI.
  `scripts/check_serving.py` ran the model exactly as the server does (light tokenizer, memory options) and
  still got 83%, so the code was fine and the difference was the **CPU**: the server reports no VNNI
  instructions, and ONNX Runtime's signed 8-bit path can overflow on such CPUs. Unsigned 8-bit weights (QUInt8)
  fixed it: 12 of 12 test requests right on the live page, and int8 slot F1 went up (63.7 → 68.2).
- **4 of the 100 checked sentences were wrong** (a wrong time, a slot on the wrong word, two garbled word orders).
  They were fixed after training, so the results script leaves those sentences out instead of comparing old
  predictions with new answers.
- **I claimed that only the writing changes between the two forms.** Reading all 560 pairs showed that 28 differ in
  a name or value and 31 have information added, removed or changed. The wording is corrected, the list is
  published, and `cmx evaluate` scores the drop again without them.
- **Ruff's default rule set is large** (407 rules); CI now prints lint errors as annotations so they can be read
  without the full log.

## Results I didn't expect

- The hardest Hinglish has **no English words at all** (pure romanized Hindi), not the most mixed.
- Romanized training data helps that band most; English training data fixes the heavily mixed bands. After the
  fix, the no-English band is still 10.5 points below Devanagari.
- Spelling noise on top of the fix adds +1.0 point, not significant.
- MuRIL matches hing-mbert on Devanagari intent, is 2.4 points behind on Hinglish intent, and 16 points worse on
  Hinglish slots.
- A Devanagari-trained model's "ask instead of act" cut-off leaks on Hinglish: tuned for 90% right on the two dev
  sets (84% Devanagari), it gets 77.8%.
- Adding the code-mixing index to deferral-curve's hand-off calibrator didn't help (0 of 3 seeds), because that
  bot isn't worse on mixed questions.

## Status

Done: data pipeline, paired Hinglish set (published on Hugging Face with a data card), data analysis, simple
models with nested CV, tuning, 6 models × 3 seeds, the degradation curve, calibration per band, error analysis,
int8 export, Hinglish-TOP transfer (with 95% ranges and macro-F1), live demo, one-command reproduce, the pip
package with a benchmark tool, slot PR-AUC and robustness slices, and a postmortem of the live incident.

Not done, on purpose or for lack of people: human annotation with an agreement score, a slice of real users'
requests, and the reverse transfer direction. They are listed in the README's limitations.
