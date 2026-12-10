# Hinglish Sentiment Analysis Using Deep Learning
## Final Project Report

## 1. Abstract

This project focuses on sentiment analysis of Hinglish (Hindi-English code-mixed) text using deep learning techniques. The objective is to classify text into three sentiment categories: Negative, Neutral and Positive.

The IIITH Codemixed Hinglish dataset, containing 3,879 records, was used. Two deep learning architectures, Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU), were implemented and evaluated.

The Bidirectional GRU achieved 59.62% test accuracy and a macro F1-score of 0.57, outperforming the LSTM model. The trained GRU model was integrated into a Streamlit web application to provide interactive sentiment predictions.

## 2. Introduction

Sentiment analysis is a Natural Language Processing (NLP) task that identifies opinions and emotions expressed in textual data.

Hinglish is a combination of Hindi and English commonly used in social media, online discussions and digital communication. Its informal spelling, code-mixing and vocabulary variations make sentiment classification challenging.

This project applies deep learning models to identify the sentiment of Hinglish sentences and provides a simple web interface for predictions.

## 3. Objectives

The main objectives are:

1. Analyze and preprocess Hinglish text data.
2. Convert text into numerical sequences for deep learning.
3. Develop LSTM and GRU sentiment classification models.
4. Compare model performance using evaluation metrics.
5. Select the better-performing model.
6. Develop a Streamlit application for sentiment prediction.

## 4. Dataset Description

**Dataset:** IIITH Codemixed Hinglish Dataset

The dataset contains 3,879 records with sentiment annotations.

### Class distribution

| Sentiment | Records |
|---|---:|
| Negative | 570 |
| Neutral | 1,957 |
| Positive | 1,352 |
| **Total** | **3,879** |

The dataset was inspected for missing values and duplicate records. No missing values or duplicate records were identified for removal. The inspected annotations showed 100% agreement.

### Dataset split

| Dataset | Records |
|---|---:|
| Training | 2,715 |
| Validation | 582 |
| Testing | 582 |
| **Total** | **3,879** |

The same dataset split was used for both models to ensure a fair comparison.

## 5. Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the original dataset.
2. Inspected the dataset structure and sentiment labels.
3. Converted text into lowercase.
4. Tokenized sentences using whitespace splitting.
5. Built the vocabulary using training data.
6. Converted words into numerical token IDs.
7. Applied padding and truncation to standardize sequence lengths.

### Sequence configuration

| Parameter | Value |
|---|---:|
| Maximum vocabulary size | 10,000 |
| Actual vocabulary size | 7,506 |
| Maximum sequence length | 50 |
| Padding ID | 0 |
| Unknown word ID | 1 |
| Number of classes | 3 |

The processed sequences were saved in `sequence_data.npz`, and the vocabulary was saved in `vocabulary.pkl`.

## 6. Model Development

Two recurrent neural network architectures were implemented.

### 6.1 Long Short-Term Memory (LSTM)

LSTM is a recurrent neural network architecture designed to learn sequential information and capture dependencies in text.

It uses memory cells and gates to control information flow through the sequence.

The LSTM model was trained on the prepared Hinglish sequences and evaluated on the test dataset.

### 6.2 Bidirectional Gated Recurrent Unit (GRU)

GRU is a recurrent neural network architecture that uses update and reset gates to learn sequential patterns.

A Bidirectional GRU was implemented to process input sequences in both forward and backward directions.

The architecture uses:

- Embedding dimension: 128
- Hidden dimension: 128
- Bidirectional GRU
- Dropout: 0.3
- Fully connected output layer
- Output classes: 3

The final GRU output was used to classify the input into Negative, Neutral or Positive sentiment.

## 7. Model Training

Both models were trained using the training dataset and monitored using the validation dataset.

Training history was recorded for each model, including:

- Training loss
- Training accuracy
- Validation loss
- Validation accuracy
- Validation macro F1-score

Early stopping was used during training to reduce unnecessary training and limit overfitting.

The GRU checkpoint was selected using validation loss. Its best saved checkpoint corresponded to epoch 2, with validation loss approximately 0.9516.

The training history also showed that training accuracy continued to increase while validation loss increased after the early epochs. This indicates overfitting.

## 8. Model Evaluation

Both models were evaluated on the same test dataset containing 582 records.

The following metrics were used:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score

### 8.1 LSTM performance

| Metric | Score |
|---|---:|
| Accuracy | 56.01% |
| Macro Precision | 0.55 |
| Macro Recall | 0.58 |
| Macro F1-score | 0.54 |
| Weighted F1-score | 0.57 |

### LSTM confusion matrix

Rows represent actual classes and columns represent predicted classes. Class order: Negative, Neutral, Positive.

| Actual / Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 58 | 19 | 9 |
| Neutral | 76 | 162 | 55 |
| Positive | 50 | 47 | 106 |

### 8.2 GRU performance

| Metric | Score |
|---|---:|
| Accuracy | 59.62% |
| Macro Precision | 0.58 |
| Macro Recall | 0.61 |
| Macro F1-score | 0.57 |
| Weighted F1-score | 0.61 |

### GRU confusion matrix

Rows represent actual classes and columns represent predicted classes. Class order: Negative, Neutral, Positive.

| Actual / Predicted | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 59 | 21 | 6 |
| Neutral | 62 | 182 | 49 |
| Positive | 46 | 51 | 106 |

## 9. Model Comparison

The final test performance comparison is shown below.

| Metric | LSTM | GRU |
|---|---:|---:|
| Accuracy | 56.01% | 59.62% |
| Macro Precision | 0.55 | 0.58 |
| Macro Recall | 0.58 | 0.61 |
| Macro F1-score | 0.54 | 0.57 |
| Weighted F1-score | 0.57 | 0.61 |

### Key findings

1. GRU achieved higher test accuracy than LSTM.
2. GRU achieved a higher macro F1-score.
3. GRU correctly classified 182 Neutral samples, compared with 162 for LSTM.
4. Both models correctly classified 106 Positive samples.
5. GRU showed better overall performance across the reported evaluation metrics.

The GRU model improved test accuracy by approximately 3.61 percentage points compared with LSTM.

Therefore, the Bidirectional GRU was selected for the Streamlit application.

## 10. Streamlit Application Development

A web application was developed using Streamlit to demonstrate the trained model.

### Application features

- Accepts user-entered Hinglish text.
- Predicts Negative, Neutral or Positive sentiment.
- Displays prediction confidence.
- Displays class-wise sentiment probabilities.
- Uses the trained Bidirectional GRU model.

### Application workflow

1. User enters a Hinglish sentence.
2. The input text is converted to lowercase.
3. The sentence is tokenized.
4. Tokens are converted into vocabulary IDs.
5. The sequence is padded or truncated to the configured length.
6. The trained GRU model generates class scores.
7. Softmax converts the scores into probabilities.
8. The application displays the predicted sentiment and confidence.

The application was successfully executed locally using Streamlit, and predictions were tested for all three sentiment categories.

### Command to run the application

```bash
python -m streamlit run ./hinglish_sentiment/app.py
```

## 11. Results and Discussion

The experimental results show that the Bidirectional GRU performed better than the LSTM model on the test dataset.

The GRU achieved 59.62% accuracy, while the LSTM achieved 56.01%.

The models showed differences in their ability to classify the three sentiment categories. Both models had difficulty distinguishing some Neutral and Negative or Positive examples.

The class distribution is imbalanced, with Neutral being the largest category and Negative being the smallest. This may affect the models' ability to learn minority-class sentiment patterns.

The training histories also indicate overfitting, as training performance improved while validation loss increased during later epochs.

## 12. Limitations

The project has the following limitations:

1. The dataset contains only 3,879 records.
2. The sentiment classes are imbalanced.
3. Hinglish spelling variations and informal expressions make text processing difficult.
4. Whitespace tokenization may not capture all linguistic variations.
5. Unknown words may reduce prediction quality.
6. The model may not generalize to every regional expression or unseen sentence.
7. The achieved test accuracy indicates that further model improvements are possible.
8. Overfitting was observed during training.

## 13. Future Enhancements

The following improvements can be considered:

1. Increase the size and diversity of the training dataset.
2. Apply more advanced text normalization.
3. Experiment with subword tokenization.
4. Use class balancing techniques.
5. Tune hyperparameters and regularization.
6. Experiment with pretrained multilingual language models.
7. Improve model generalization through additional validation.
8. Deploy the Streamlit application online.

## 14. Conclusion

This project successfully demonstrates Hinglish sentiment classification using deep learning.

Two recurrent neural network models, LSTM and Bidirectional GRU, were implemented and evaluated using the IIITH Codemixed Hinglish dataset.

The Bidirectional GRU achieved better performance, with 59.62% test accuracy and a macro F1-score of 0.57, compared with 56.01% accuracy and a macro F1-score of 0.54 for LSTM.

The trained GRU model was integrated into a Streamlit application, allowing users to enter Hinglish sentences and receive sentiment predictions with confidence scores.

Overall, the project covers the complete workflow of text preprocessing, sequence preparation, deep learning model development, model evaluation and application development.

## 15. Tools and Technologies

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Natural Language Processing
- Deep Learning

## 16. Project Deliverables

The project includes:

- Raw and processed dataset files.
- Text preprocessing and sequence preparation scripts.
- Trained LSTM and GRU model files.
- Model evaluation reports.
- Confusion matrices.
- Model comparison results and charts.
- Streamlit sentiment analysis application.
- Project README documentation.