"""codemix-nlu live page: the same request, answered by a model trained on English and by one trained on
English + Hinglish. Runs on a free Hugging Face Space (ZeroGPU); the models come from the codemix-nlu model repo."""

import gradio as gr
import spaces
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

REPO = "vaibhav-4-ai/codemix-nlu"


def load(folder):
    """One trained model from the Hugging Face model repo, ready to classify sentences on the GPU."""
    tokenizer = AutoTokenizer.from_pretrained(REPO, subfolder=folder)
    model = AutoModelForSequenceClassification.from_pretrained(REPO, subfolder=folder)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, device="cuda")


english_only = load("english")
english_hinglish = load("english-hinglish")


def describe(guess):
    # The score is the model's own number, not a checked probability.
    return guess["label"] + "   (score " + str(round(100 * guess["score"])) + "%)"


@spaces.GPU   # ZeroGPU lends this function a GPU only while it runs
def answer(sentence):
    return describe(english_only(sentence)[0]), describe(english_hinglish(sentence)[0])


page = gr.Interface(
    fn=answer,
    inputs=gr.Textbox(label="A request to a voice assistant, in English or Hinglish"),
    outputs=[gr.Textbox(label="Model trained on English only"),
             gr.Textbox(label="Model trained on English + Hinglish")],
    examples=["wake me up at 10 o clock", "subah 6 baje ka alarm laga do", "arijit singh ke gaane bajao",
              "10 minute ka timer laga do", "aaj baarish hogi kya"],
    title="codemix-nlu",
    description="Does a model trained on English understand Hinglish? Type a request and compare the two models. "
                "Code and results: https://github.com/vaibhav-4-ai/codemix-nlu",
)
page.launch()
