# codemix-nlu

**Does a model trained on English requests understand the same requests typed in Hinglish?**

**Try it live:** [huggingface.co/spaces/vaibhav-4-ai/codemix-nlu](https://huggingface.co/spaces/vaibhav-4-ai/codemix-nlu)
(type a request, see both models answer; the free page may take a minute to wake up, and if it says
"ZeroGPU quota exceeded", log in to Hugging Face for more free runs)

People in India often type Hindi in English letters, mixed with English words. A voice assistant trained on English
sees this:

| English | Hinglish | Intent |
|---|---|---|
| wake me up at 10 o clock | mujhe 10 bajhe jaga dena | CREATE_ALARM |

This project measures how much accuracy that costs, and whether adding Hinglish examples to training fixes it, for
a simple model and for two transformers: a general multilingual one, and MuRIL, which had already seen Hindi
written in English letters before training.

## Result

Accuracy (%) on 5,345 test requests, each written in English and in Hinglish. Transformers: average of 3 runs.

| Model | Trained on | English | Hinglish | Drop | Hinglish macro-F1 |
|---|---|---|---|---|---|
| Always guess the most common intent | – | 17.0 | 17.0 | 0.0 | 1.3 |
| TF-IDF + logistic regression | English | 86.0 | 62.2 | 23.8 | 37.3 |
| TF-IDF + logistic regression | English + Hinglish | 87.5 | 85.9 | 1.6 | 71.2 |
| DistilBERT (multilingual) | English | 92.7 | 57.5 | 35.1 | 44.4 |
| DistilBERT (multilingual) | English + Hinglish | 92.4 | 89.5 | 2.9 | 79.5 |
| MuRIL | English | 84.1 | 71.6 | 12.4 | 42.5 |
| MuRIL | English + Hinglish | **93.0** | **91.7** | **1.3** | **81.3** |

What this shows:
- **Trained on English only, every model loses a lot on Hinglish.** The best English model (DistilBERT, 92.7%)
  falls to 57.5%.
- **Adding Hinglish to training fixes most of it.** The drop shrinks from 12–35 points to 1–3 points, without hurting
  English.
- **MuRIL, which had seen Hindi in English letters before, drops the least** (12 points vs 35 for DistilBERT) and is
  the best model overall. But trained on English only, it is weaker on English and on rare intents (English
  macro-F1 52.6 vs 83.8), so it is not simply better at everything.
- **Luck matters when the model never saw Hinglish:** DistilBERT trained on English scored between 50.9% and 61.3%
  on Hinglish across 3 runs. With Hinglish in training, the 3 runs were within 1 point of each other.

## Data

[Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) (Agarwal et al., 2022,
[arXiv 2211.07514](https://arxiv.org/abs/2211.07514), Apache-2.0), the human-written part. **Every request was
written by people in English and in Hinglish, with one shared label.** No data in this project is generated.

The notebook downloads one fixed version of the files, then:
- removes 574 training and 324 validation rows whose text also appears in the test file (leakage);
- keeps the 22 intents with at least 20 training examples.

That leaves 2,167 train, 927 validation and 5,345 test requests.

## What the notebook does

| Step | What | Why |
|---|---|---|
| 1 | Load train, validation, test | learn on one, watch training on one, score on one |
| 2 | Count the intents | they're unbalanced, so macro-F1 is reported too |
| 3 | Remove test repeats and rare intents | a model shouldn't be scored on sentences it learned from |
| 4 | Always guess the most common intent | the baseline every model must beat |
| 5 | TF-IDF + logistic regression | a simple model first |
| 6 | DistilBERT (multilingual) and MuRIL, fine-tuned with a hand-written PyTorch loop, 3 runs each | does a transformer do better, and does having seen Hinglish-style text help? |
| 7 | Results table | accuracy and macro-F1, English vs Hinglish, the drop, and how much the 3 runs differ |
| 8 | Mistakes, and your own sentence | what goes wrong, in real examples |
| 9 | Put the models and the live page on Hugging Face (off until switched on) | anyone can try or reuse them |

Each model is trained on English only, then on English + Hinglish. The live page and the package use the
transformer with the better Hinglish score on the validation set (MuRIL).

**Trained models:** [huggingface.co/vaibhav-4-ai/codemix-nlu](https://huggingface.co/vaibhav-4-ai/codemix-nlu)

## Run it

**See the full run with all outputs:** [kaggle.com/code/vaibhav4ai/codemix-nlu](https://www.kaggle.com/code/vaibhav4ai/codemix-nlu)

To run it yourself, open `codemix.ipynb` in [Kaggle](https://www.kaggle.com) (free): **File → Import Notebook**, set **Accelerator: GPU
T4** and **Internet: on**, then **Run all**. About 1 to 1.5 hours. Everything it needs (pandas, scikit-learn, PyTorch,
transformers, huggingface_hub) is already installed there. Step 9 sends nothing unless you switch it on.

## Use the model in your own code

```
pip install codemix-nlu
```

```python
from codemix_nlu import predict

predict("arijit singh ke gaane bajao")                        # trained on English + Hinglish: PLAY_MUSIC, 99%
predict("arijit singh ke gaane bajao", trained_on="english")  # trained on English only: PLAY_MUSIC, 19%
```

It returns the intent and the model's score. The first call downloads the model (several hundred MB).

## Files

| File | What it is |
|---|---|
| `codemix.ipynb` | the whole experiment, steps 1–9 |
| `space/app.py` | the live page (Hugging Face Space, free ZeroGPU) |
| `codemix_nlu/__init__.py`, `pyproject.toml` | the `pip install` package |
| `.github/workflows/publish.yml` | publishes the package to PyPI when a version tag like `v2.0.0` is pushed |

## Tools

Python · pandas · scikit-learn · PyTorch · Hugging Face `transformers` · Gradio · a free Kaggle GPU · Hugging Face
(models, live page) · PyPI.

## Limits

- 3 runs per transformer show how much luck moves the score, but 3 is still a small number.
- Both transformers use the same learning rate (5e-5), not tuned for each one. The number of epochs is chosen by
  early stopping on the validation set (up to 10), because MuRIL learns much more slowly than DistilBERT.
- The test set covers 22 intents in 8 assistant domains (alarms, weather, music, ...), not every kind of request.
- The labels come from the dataset. Some look questionable (a "weekly reminder" labelled as an alarm), and they
  were not changed.

## Next steps (not done yet)

- **Does reading Hinglish before training help?** Compare
  [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-base) with
  [HingRoBERTa](https://huggingface.co/l3cube-pune/hing-roberta), which is the same model trained further on Hinglish
  text. Because the two models are otherwise identical, any difference comes from that extra Hinglish reading. In the
  notebook this is two more entries in step 6.
- **More human-written data.** Hinglish-TOP is the only public, human-written Hinglish intent dataset with an English
  version of every request that I could find (Hugging Face, Kaggle, papers). If a larger one appears, the same
  notebook can test on it.

## Licence

Code: Apache 2.0. Data: Hinglish-TOP, Apache 2.0, © Google.
