# 💬 Sentiment Analysis with Transformers

> **Independent learning project / reproduction study** by **Visharth Dhorajiya**.
> Fine-tunes **DistilBERT** (Hugging Face) on the public **IMDB reviews** dataset to
> learn the modern NLP fine-tuning workflow. Not a production system.

End-to-end transformer pipeline: tokenize → fine-tune **DistilBERT** → evaluate →
serve real-time predictions in a **Streamlit** app.

## 📊 Results (IMDB, held-out test)

| Metric | Score |
|--------|-------|
| Accuracy | **~0.93** |
| F1 | ~0.93 |

*Typical results fine-tuning DistilBERT on IMDB; vary with epochs/seed.*

## 🧠 Pipeline

```mermaid
flowchart LR
    A[IMDB reviews] --> B[DistilBERT tokenizer]
    B --> C[Fine-tune DistilBERT - HF Trainer]
    C --> D[Evaluate accuracy / F1]
    C --> E[Save model]
    E --> F[Streamlit app - live scoring]
```

## 🚀 Quickstart

```bash
git clone https://github.com/Visharth7874/sentiment-analysis-transformers.git
cd sentiment-analysis-transformers
pip install -r requirements.txt

python train.py            # fine-tunes DistilBERT on IMDB (uses HF datasets)
streamlit run app.py       # live sentiment demo (zero-shot if no fine-tuned model)
```

## 🗂 Structure
```
├── README.md
├── requirements.txt
├── .gitignore
├── train.py       # fine-tune + evaluate
└── app.py         # Streamlit inference demo
```

## 🛠 Tech stack
Python · Hugging Face Transformers · Datasets · PyTorch · DistilBERT · Streamlit

## 📚 Credits
Model: `distilbert-base-uncased` (Hugging Face). Dataset: **IMDB** (Maas et al., 2011).
Personal learning reproduction — re-implemented in my own way.

## 📄 License
MIT
