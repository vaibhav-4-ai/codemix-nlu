# codemix-nlu

**Does a model trained on English requests understand the same requests typed in Hinglish?**

**Try it live:** [huggingface.co/spaces/vaibhav-4-ai/codemix-nlu](https://huggingface.co/spaces/vaibhav-4-ai/codemix-nlu)
(type a request, see both models answer; the free page may take a minute to wake up)

People in India often type Hindi in English letters, mixed with English words. A voice assistant trained on English
sees this:

| English | Hinglish | Intent |
|---|---|---|
| wake me up at 10 o clock | mujhe 10 bajhe jaga dena | CREATE_ALARM |

This project measures how much accuracy that costs, and whether adding Hinglish examples to training fixes it, for
a simple model and for two transformers: a general multilingual one, and MuRIL, which had already seen Hindi
written in English letters before training.

## Result

*(filled in from the notebook's results table after the first full run)*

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
transformer with the better Hinglish score on the validation set.

**Trained models:** [huggingface.co/vaibhav-4-ai/codemix-nlu](https://huggingface.co/vaibhav-4-ai/codemix-nlu)

## Run it

Open `codemix.ipynb` in [Kaggle](https://www.kaggle.com) (free): **File → Import Notebook**, set **Accelerator: GPU
T4** and **Internet: on**, then **Run all**. About 1 to 1.5 hours. Everything it needs (pandas, scikit-learn, PyTorch,
transformers, huggingface_hub) is already installed there. Step 9 sends nothing unless you switch it on.

## Use the model in your own code

```
pip install codemix-nlu
```

```python
from codemix_nlu import predict

predict("mujhe 10 bajhe jaga dena")                        # model trained on English + Hinglish
predict("mujhe 10 bajhe jaga dena", trained_on="english")  # model trained on English only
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
