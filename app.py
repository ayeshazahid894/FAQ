import streamlit as st
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fuzzywuzzy import fuzz

# Download required NLTK resources

for resource in ['punkt', 'punkt_tab', 'stopwords']:
    try:
        nltk.data.find(resource)
    except LookupError:
        nltk.download(resource, quiet=True)

#  Define FAQs

faqs = {
    "What is AI?": "AI stands for Artificial Intelligence. It refers to systems or machines that mimic human intelligence.",
    "Define Artificial Intelligence": "AI stands for Artificial Intelligence. It refers to systems or machines that mimic human intelligence.",
    "What is machine learning?": "Machine learning is a branch of AI focused on building systems that learn from data.",
    "Explain deep learning": "Deep learning uses neural networks with many layers to analyze complex patterns in data.",
    "What is NLP?": "NLP stands for Natural Language Processing. It helps computers understand and process human language.",
    "What is ChatGPT?": "ChatGPT is a language model created by OpenAI that can generate human-like text and answer questions."
}

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stopwords.words('english')]
    return " ".join(tokens)

@st.cache_resource
def load_vectorizer(faqs):
    processed_questions = [preprocess_text(q) for q in faqs.keys()]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(processed_questions)
    return vectorizer, tfidf_matrix

vectorizer, tfidf_matrix = load_vectorizer(faqs)

def chatbot_response(user_input):
    user_input_processed = preprocess_text(user_input)
    user_vector = vectorizer.transform([user_input_processed])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix)
    best_match = similarity_scores.argmax()
    best_score = similarity_scores[0][best_match]

    if best_score > 0.1:
        return list(faqs.values())[best_match]

    ratios = [fuzz.ratio(user_input.lower(), q.lower()) for q in faqs.keys()]
    max_ratio = max(ratios)
    if max_ratio > 50:
        idx = ratios.index(max_ratio)
        return list(faqs.values())[idx]

    return "Sorry, I’m not sure about that. Can you rephrase your question?"

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 FAQ Chatbot")
st.write("Ask me something about AI, Machine Learning, Deep Learning, or NLP!")

user_input = st.text_input("Your Question:", placeholder="Type your question here...")

if st.button("Ask"):
    if user_input.strip():
        answer = chatbot_response(user_input)
        st.markdown(f"**You:** {user_input}")
        st.markdown(f"**Bot:** {answer}")
    else:
        st.warning("Please type a question first.")
