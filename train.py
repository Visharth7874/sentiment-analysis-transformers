"""Fine-tune DistilBERT for sentiment on IMDB.

Independent learning project by Visharth Dhorajiya.
Run: python train.py
"""
import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

MODEL = "distilbert-base-uncased"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds)}


def main():
    ds = load_dataset("imdb")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    ds = ds.map(tok, batched=True)
    # Smaller subsets keep this runnable on modest hardware; scale up for full results.
    train = ds["train"].shuffle(seed=42).select(range(5000))
    test = ds["test"].shuffle(seed=42).select(range(2000))

    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
    args = TrainingArguments(
        output_dir="results", eval_strategy="epoch", num_train_epochs=2,
        per_device_train_batch_size=16, per_device_eval_batch_size=32,
        learning_rate=2e-5, weight_decay=0.01, logging_steps=50, report_to=[])

    trainer = Trainer(
        model=model, args=args, train_dataset=train, eval_dataset=test,
        tokenizer=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics)

    trainer.train()
    print(trainer.evaluate())
    trainer.save_model("model")
    tokenizer.save_pretrained("model")


if __name__ == "__main__":
    main()
