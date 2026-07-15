# Twitter Sentiment Analysis: LSTM Architecture Comparison

A 4-class sentiment classifier for tweets about the Borderlands game franchise, comparing four recurrent neural network architectures — Simple LSTM, Stacked LSTM, Bidirectional LSTM, and a CNN-LSTM hybrid — to identify which design actually learns the task, not just which one looks best on paper.

**[View the analysis notebook](./twitter_sentiment_lstm_analysis.ipynb)**
**[EDA Report (PDF)](./Borderlands_Twitter_EDA_Report.pdf)** · **[Model Comparison Report (PDF)](./LSTM_Model_Comparison_Report.pdf)**

---

## Project Overview

Brand and product sentiment on social media is noisy, informal, and highly imbalanced by nature — exactly the conditions that make simple model architectures fail silently. This project builds a full NLP pipeline (cleaning, tokenization, embedding) and trains four LSTM-family architectures side by side to see which one actually generalizes, using inference speed as a secondary, production-relevant metric.

## Dataset

- **Size:** 74,682 tweets referencing Borderlands
- **Fields:** tweet ID, topic/entity, sentiment label, tweet text
- **Classes:** Positive, Negative, Neutral, Irrelevant (4-class classification)

## Methodology

1. **Text preprocessing** — cleaning, lowercasing, stopword removal, and lemmatization (NLTK)
2. **Tokenization & sequencing** — Keras `Tokenizer` with a 10,000-word vocabulary, sequences padded/truncated to a max length of 100 tokens
3. **Embedding** — 128-dimensional learned word embeddings
4. **Model architectures compared:**
   - Simple LSTM
   - Stacked LSTM (multiple LSTM layers)
   - Bidirectional LSTM
   - CNN-LSTM hybrid
5. **Training** — 80/20 train-test split, batch size 32, trained with Keras/TensorFlow
6. **Evaluation** — accuracy, F1-score, precision, recall, confusion matrices, and inference speed benchmarking (time to predict 100 samples)
7. **Reporting** — results compiled into a 6-page PDF report (training curves, confusion matrices, final rankings, recommendations)

## Results

| Model | Accuracy | F1-Score | Precision | Recall | Inference (100 samples) |
|---|---|---|---|---|---|
| **Bidirectional LSTM** ⭐ | **0.801** | **0.800** | 0.804 | 0.801 | 0.683s |
| CNN-LSTM | 0.784 | 0.784 | 0.795 | 0.784 | 0.202s |
| Simple LSTM | 0.303 | 0.141 | 0.092 | 0.303 | 0.222s |
| Stacked LSTM | 0.303 | 0.141 | 0.092 | 0.303 | 0.782s |

**Bidirectional LSTM was the strongest model overall**, reaching 80.1% accuracy by reading each tweet's context in both directions. CNN-LSTM was a close second and the fastest of the two models that actually learned the task, making it a strong candidate where inference latency matters more than the last few points of accuracy.

### Key finding: two architectures failed to learn

Simple LSTM and Stacked LSTM both plateaued at 30.3% accuracy with a notably low F1-score (0.141) despite equal recall — a pattern consistent with the model collapsing to predicting a single majority class rather than learning to discriminate between sentiments. Bidirectional LSTM and CNN-LSTM, by contrast, both trained successfully. This is a useful, honest result: it shows that architecture choice — not just data or preprocessing — was the deciding factor here, and that "more layers" (Stacked LSTM) didn't help without also adding the bidirectional context that let the model actually pick up on sentiment-bearing patterns in both directions of a sentence.

## Tech Stack

- **Python** — pandas, NumPy for data processing
- **NLTK** — text cleaning, stopword removal, lemmatization
- **TensorFlow/Keras** — Tokenizer, Embedding, LSTM/Bidirectional/Conv1D layers, model training and evaluation
- **scikit-learn** — train/test split, evaluation metrics
- **Matplotlib, Seaborn** — training curves, confusion matrices, and the compiled comparison report

## Repository Structure

```
├── README.md
├── twitter_sentiment_lstm_analysis.ipynb   # Full pipeline: preprocessing, 4 architectures, evaluation
├── Borderlands_Twitter_EDA_Report.pdf      # Dataset overview and exploratory analysis
├── LSTM_Model_Comparison_Report.pdf        # 6-page model comparison report
└── data/
    └── twitter_training_dataset.csv        # Raw labeled tweet dataset
```

## Running It Locally

```bash
git clone <your-repo-url>
cd twitter-sentiment-lstm
pip install pandas numpy nltk tensorflow scikit-learn matplotlib seaborn
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"
jupyter notebook twitter_sentiment_lstm_analysis.ipynb
```

## Author

**Jean Pierre Menoumba**
[LinkedIn](https://www.linkedin.com/in/jpmenoumba) · [menoob@yahoo.fr](mailto:menoob@yahoo.fr)

---
*This project uses a public Twitter sentiment dataset for educational and portfolio purposes.*
