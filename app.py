from pathlib import Path
import streamlit as st
import joblib
from preprocess import preprocess_text
from summarize import summarize_text

st.set_page_config(page_title='Fake News Detector', page_icon='📰')
st.title('Fake News Detection and Summarization')
st.caption('Machine learning classification and BART summarization')

@st.cache_resource
def load_model(name):
    folder = Path(__file__).resolve().parent / 'models'
    return joblib.load(folder / f'{name}.pkl'), joblib.load(folder / 'vectorizer.pkl')

choice = st.selectbox('Classification model', ['Decision Tree', 'Logistic Regression'])
article = st.text_area('Enter news article', height=250)
include_summary = st.checkbox('Generate summary', value=True)
if st.button('Analyze news'):
    if not article.strip():
        st.warning('Please enter a news article.')
    else:
        try:
            model, vectorizer = load_model(choice.lower().replace(' ', '_'))
            features = vectorizer.transform([preprocess_text(article)])
            if features.nnz == 0:
                st.warning('Not enough recognized words to classify this article.')
            else:
                prediction = model.predict(features)[0]
                if prediction == 0:
                    st.error('Prediction: Fake news')
                else:
                    st.success('Prediction: Real news')
                st.caption('This prediction reflects learned text patterns, not verified facts.')
                if include_summary:
                    with st.spinner('Generating summary...'):
                        st.subheader('Article summary')
                        st.write(summarize_text(article))
        except FileNotFoundError:
            st.error('Model files not found. Run python train.py first.')
        except Exception as exc:
            st.error(f'Analysis failed: {exc}')
