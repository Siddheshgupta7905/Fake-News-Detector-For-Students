from functools import lru_cache

@lru_cache(maxsize=1)
def load_summarizer():
    from transformers import pipeline
    return pipeline('summarization', model='facebook/bart-large-cnn', device=-1)

def summarize_text(text):
    summarizer = load_summarizer()
    tokens = summarizer.tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) < 50:
        return text
    chunks = [tokens[i:i+900] for i in range(0, len(tokens), 900)]
    summaries = []
    for chunk in chunks:
        if len(chunk) < 50:
            summaries.append(summarizer.tokenizer.decode(chunk, skip_special_tokens=True))
            continue
        result = summarizer(summarizer.tokenizer.decode(chunk, skip_special_tokens=True), max_new_tokens=min(120, max(20, len(chunk)//2)), do_sample=False, truncation=True)
        summaries.append(result[0]['summary_text'])
    return ' '.join(summaries)
