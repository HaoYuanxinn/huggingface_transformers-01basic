from transformers import pipeline

qa = pipeline("question-answering")

context = "Hugging Face is a company that provides open-source tools for machine learning."
question = "What does Hugging Face provide?"

result = qa(
    question=question,
    context=context
)

print(result)