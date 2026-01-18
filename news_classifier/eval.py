from transformers import pipeline
from datasets import load_dataset
import evaluate

# Load saved model
classifier = pipeline("text-classification", model="./fine_tuned_bert_news")
test_data = load_dataset("ag_news", split="test[:100]") # Test on first 100 samples

# Run predictions
results = classifier(test_data["text"])
predictions = [int(res['label'].split('_')[1]) for res in results]
references = test_data["label"]

# Calculate Metrics
acc = evaluate.load("accuracy").compute(predictions=predictions, references=references)
f1 = evaluate.load("f1").compute(predictions=predictions, references=references, average="weighted")

print(f"Final Accuracy: {acc['accuracy']:.4f}")
print(f"Final F1-Score: {f1['f1']:.4f}")