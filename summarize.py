from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(text):
    if len(text.split()) < 50:
        return "Text too short to summarize."
    summary = summarizer(text, max_length=60, min_length=25, do_sample=False)
    return summary[0]["summary_text"]
