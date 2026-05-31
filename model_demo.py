import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

text = "I love Transformers."

inputs = tokenizer(
    text,
    return_tensors="pt"
)

model.eval()

with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits
predicted_class_id = torch.argmax(logits, dim=-1).item()

print(model.config.id2label)
print(model.config.label2id)

print("logits:", logits)
print("predicted class id:", predicted_class_id)
print("label:", model.config.id2label[predicted_class_id])

probs = torch.softmax(logits, dim=-1)
print("probabilities:", probs)