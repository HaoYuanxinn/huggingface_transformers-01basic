from transformers import AutoTokenizer

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)

texts = [
    "I love Transformers.",
    "This is a very useful library for NLP tasks."
]

encoded = tokenizer(
    texts,
    padding="max_length",
    truncation=True,
    max_length=16,
    return_tensors="pt"
)

print(encoded)
print(encoded["input_ids"].shape)
print(encoded["attention_mask"].shape)