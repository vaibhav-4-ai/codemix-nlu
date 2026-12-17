"""Which intent is an English or Hinglish voice-assistant request? Uses the codemix-nlu models on Hugging Face.

    from codemix_nlu import predict
    predict("arijit singh ke gaane bajao")   # -> {"intent": "PLAY_MUSIC", "score": ...}

The first call downloads the model (several hundred MB) and keeps it in memory for the next calls.
"""

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

__version__ = "2.0.0"

REPO = "vaibhav-4-ai/codemix-nlu"
MODELS = ["english", "english-hinglish"]   # trained on English only, or on English + Hinglish
loaded = {}   # model name -> ready model, filled the first time each one is asked for


def load(trained_on="english-hinglish"):
    if trained_on not in MODELS:
        raise ValueError("trained_on must be one of " + str(MODELS))
    if trained_on not in loaded:
        tokenizer = AutoTokenizer.from_pretrained(REPO, subfolder=trained_on)
        model = AutoModelForSequenceClassification.from_pretrained(REPO, subfolder=trained_on)
        loaded[trained_on] = pipeline("text-classification", model=model, tokenizer=tokenizer)
    return loaded[trained_on]


def predict(sentence, trained_on="english-hinglish"):
    """The intent the model picks, and its score (the model's own number between 0 and 1)."""
    guess = load(trained_on)(sentence)[0]
    return {"intent": guess["label"], "score": round(guess["score"], 3)}
