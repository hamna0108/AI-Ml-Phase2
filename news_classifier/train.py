from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import evaluate

# 1. Load Data
dataset = load_dataset("ag_news")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# 2. Preprocess
def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

tokenized_ag = dataset.map(preprocess_function, batched=True)

# 3. Model & Metrics
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=4)
acc_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": acc_metric.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1_metric.compute(predictions=preds, references=labels, average="weighted")["f1"]
    }

# 4. Train
args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    num_train_epochs=3,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_ag["train"].shuffle(seed=42).select(range(5000)), # Subset for speed
    eval_dataset=tokenized_ag["test"],
    compute_metrics=compute_metrics,
)

trainer.train()
model.save_pretrained("./fine_tuned_bert_news")
tokenizer.save_pretrained("./fine_tuned_bert_news")
print("Model saved to ./fine_tuned_bert_news")