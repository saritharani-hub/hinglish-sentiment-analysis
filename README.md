# Hinglish Sentiment Analysis Using Deep Learning

## 1. Project Overview

This project focuses on sentiment classification of Hinglish (Hindi-English code-mixed) text using deep learning techniques.

The system classifies user-provided sentences into three sentiment categories:

- Negative
- Neutral
- Positive

Two deep learning models, Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU), were developed and evaluated. A Streamlit web application was created using the trained Bidirectional GRU model.

## Application Screenshots

The Streamlit application predicts sentiment from Hinglish text and displays the predicted class and confidence.

### Positive Sentiment
![Positive Sentiment](screenshots/Screenshot%202026-12-09%20232927.png)

### Neutral Sentiment
![Neutral Sentiment](screenshots/Screenshot%202026-12-09%20233023.png)

### Negative Sentiment
![Negative Sentiment](screenshots/Screenshot%202026-12-09%20233107.png)
## 2. Dataset Information

**Dataset:** IIITH Codemixed Hinglish Dataset

- Total records: 3,879
- Negative: 570
- Neutral: 1,957
- Positive: 1,352
- Missing values: None
- Duplicate records: None removed
- Annotation agreement: 100% in the inspected records

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 2,715 |
| Validation | 582 |
| Testing | 582 |
| **Total** | **3,879** |

## 3. Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the Hinglish dataset.
2. Checked missing values and duplicate records.
3. Converted text into lowercase.
4. Tokenized sentences using whitespace splitting.
5. Created a vocabulary using training data.
6. Converted words into numerical sequences.
7. Applied padding and truncation.

### Sequence Configuration

- Maximum vocabulary size: 10,000
- Actual vocabulary size: 7,506
- Maximum sequence length: 50
- Padding ID: 0
- Unknown word ID: 1
- Number of sentiment classes: 3

## 4. Deep Learning Models

### LSTM Model

A Long Short-Term Memory network was implemented for sentiment classification.

### GRU Model

A Bidirectional GRU network was implemented to capture contextual information from both directions of the input sequence.

The GRU model uses:
- Embedding dimension: 128
- Hidden dimension: 128
- Bidirectional GRU
- Dropout: 0.3
- Three output classes

## 5. Model Evaluation and Comparison

Both models were evaluated using the same test dataset containing 582 records.

| Metric | LSTM | GRU |
|---|---:|---:|
| Accuracy | 56.01% | 59.62% |
| Macro Precision | 0.55 | 0.58 |
| Macro Recall | 0.58 | 0.61 |
| Macro F1-score | 0.54 | 0.57 |
| Weighted F1-score | 0.57 | 0.61 |

### Best Model

The Bidirectional GRU achieved better overall test performance than the LSTM model.

- Best accuracy: GRU
- Best macro F1-score: GRU
- GRU test accuracy: 59.62%

Therefore, the trained GRU model was selected for the Streamlit application.

## 6. Streamlit Web Application

A web application was developed using Streamlit.

## Application Demonstration

The Streamlit application was tested with three sample Hinglish sentences:

| Input Sentence | Predicted Sentiment |
|---|---|
| Bahut accha video hai, mujhe pasand aaya | Positive |
| Aaj meeting hai | Neutral |
| Mujhe yeh bilkul pasand nahi hai | Negative |

The application displays the predicted sentiment, prediction confidence and class-wise probabilities.

### Application Features

- Enter a Hinglish sentence.
- Predict sentiment as Negative, Neutral or Positive.
- Display prediction confidence.
- Display class-wise prediction probabilities.
- Load the trained Bidirectional GRU model.

### Run the Application

From the main project workspace, execute:

```bash
python -m streamlit run app.py
```

The application opens in the browser at:

```text
http://localhost:8501
```

## 7. Project Structure

```text
hinglish_sentiment/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   │   └── IIITH_Codemixed.txt
│   │
│   └── processed/
│       ├── hinglish_processed.csv
│       ├── label_mapping.json
│       ├── sequence_config.json
│       ├── sequence_data.npz
│       └── vocabulary.pkl
│
├── models/
│   ├── best_lstm_model.pth
│   └── best_gru_model.pth
│
├── results/
│   ├── class_wise_model_comparison.csv
│   ├── gru_classification_report.txt
│   ├── gru_confusion_matrix.csv
│   ├── gru_training_history.csv
│   ├── lstm_classification_report.txt
│   ├── lstm_confusion_matrix.csv
│   ├── lstm_training_history.csv
│   ├── lstm_gru_confusion_comparison.png
│   ├── macro_metrics_comparison.png
│   ├── model_comparison.csv
│   ├── model_performance_comparison.png
│   └── training_history_comparison.png
│
└── src/
    ├── preprocess.py
    ├── prepare_sequences.py
    ├── train_lstm.py
    ├── train_gru.py
    └── compare_models.py
```

## 8. Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Deep Learning
- Natural Language Processing

## 9. Limitations

- The dataset is relatively small.
- Hinglish spelling variations and informal language can affect predictions.
- The dataset contains more Neutral examples than Negative examples.
- The models may not generalize to every regional expression or unseen word.
- The test accuracy indicates that further improvements are possible.

## 10. Conclusion

This project demonstrates the use of deep learning for sentiment analysis of Hinglish text.

Both LSTM and Bidirectional GRU models were developed and compared. The Bidirectional GRU achieved 59.62% test accuracy and a macro F1-score of 0.57, outperforming the LSTM model on the reported evaluation metrics.

The trained GRU model was integrated into a Streamlit application for interactive sentiment prediction.

The project provides a practical implementation of text preprocessing, sequence preparation, deep learning model training, model evaluation and web application development.