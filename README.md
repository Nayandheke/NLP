# SMS Spam Guard 🛡️

SMS Spam Guard is a professional-grade Machine Learning application designed to classify SMS messages as either **Spam** or **Ham** (Legitimate). Built with Python and Streamlit, it provides a clean interface for real-time message analysis.

## 🚀 Features

- **Real-time Prediction:** Instantly classify messages with high accuracy.
- **NLP Preprocessing:** Advanced text cleaning including stopword removal and lemmatization.
- **Modern UI:** Clean and intuitive interface built with Streamlit.
- **Modular Codebase:** Organized structure with separate training and prediction logic.

## 📂 Project Structure

```text
SMS-Spam-Guard/
├── data/               # Raw dataset (SMSSpamCollection)
├── models/             # Trained model and vectorizer
├── notebooks/          # Exploratory analysis and tutorials
├── src/                # Source code (preprocessing logic)
├── app.py              # Streamlit web application
├── train.py            # Model training script
└── requirements.txt    # Project dependencies
```

## 🛠️ Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/SMS-Spam-Guard.git
   cd SMS-Spam-Guard
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model (Optional):**
   The repository comes with a pre-trained model. If you want to retrain it:
   ```bash
   python train.py
   ```

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```

## 🧠 Model Information

- **Algorithm:** Multinomial Naive Bayes
- **Vectorization:** CountVectorizer (Bag of Words)
- **Accuracy:** ~98.6%
- **Dataset:** SMS Spam Collection (UCI Machine Learning Repository)

## 🤝 Contributing

Feel free to fork this project, report issues, or submit pull requests to improve the classifier.
