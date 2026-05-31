from transformers import pipeline

model_dir = "outputs/final_text_cls_model"

classifier = pipeline(
    task="sentiment-analysis",
    model=model_dir,
    tokenizer=model_dir
)

texts = [
    "I love this course.",
    "This experience is terrible.",
    "The product is very useful."
]

results = classifier(texts)

for text, result in zip(texts, results):
    print("text:", text)
    print("result:", result)
    print("-" * 50)