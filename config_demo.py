from transformers import AutoConfig

model_name = "distilbert-base-uncased-finetuned-sst-2-english"

config = AutoConfig.from_pretrained(model_name)

print("model_type:", config.model_type)
print("num_labels:", config.num_labels)
print("id2label:", config.id2label)
print("label2id:", config.label2id)

print("vocab_size:", config.vocab_size)
print("hidden_size:", config.hidden_size)
print("num_hidden_layers:", config.num_hidden_layers)
print("num_attention_heads:", config.num_attention_heads)