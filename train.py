from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from preprocess import preprocess_text

BASE = Path(__file__).resolve().parent

def train():
    path = BASE / 'News.csv'
    if not path.exists():
        path = BASE / 'data.csv'
    data = pd.read_csv(path)
    if not {'text', 'class'}.issubset(data.columns):
        raise ValueError('CSV must contain text and class columns (0=fake, 1=real).')
    data = data.dropna(subset=['text', 'class']).copy()
    data['class'] = pd.to_numeric(data['class'], errors='raise')
    if set(data['class']) != {0, 1}:
        raise ValueError('Both binary classes 0 and 1 are required.')
    data['text'] = data['text'].map(preprocess_text)
    data = data[data['text'].str.strip().ne('')]
    x_train, x_test, y_train, y_test = train_test_split(data['text'], data['class'], test_size=0.25, random_state=42, stratify=data['class'])
    vectorizer = TfidfVectorizer()
    x_train = vectorizer.fit_transform(x_train)
    x_test = vectorizer.transform(x_test)
    folder = BASE / 'models'
    folder.mkdir(exist_ok=True)
    joblib.dump(vectorizer, folder / 'vectorizer.pkl')
    for name, model in [('logistic_regression', LogisticRegression(max_iter=1000)), ('decision_tree', DecisionTreeClassifier(random_state=42))]:
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        print(name, 'Training accuracy:', accuracy_score(y_train, model.predict(x_train)))
        print('Testing accuracy:', accuracy_score(y_test, predictions))
        print(classification_report(y_test, predictions, zero_division=0))
        joblib.dump(model, folder / f'{name}.pkl')

if __name__ == '__main__':
    train()
