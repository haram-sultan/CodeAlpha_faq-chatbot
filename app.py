
import string
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. FAQ DATASET (Directly Embedded)
# ==========================================
FAQ_DATA = [
    {
        "question": "What is CodeAlpha?",
        "answer": "CodeAlpha is a platform that provides virtual internship opportunities to students in various domains like Web Development, Python, AI, and Machine Learning to enhance their technical skills.",
    },
    {
        "question": "What is the duration of the internship?",
        "answer": "The standard duration of the CodeAlpha internship is 4 weeks (1 month).",
    },
    {
        "question": "How many tasks do I need to complete to get a certificate?",
        "answer": "According to the instructions, you need to complete at least 2 or 3 tasks out of the 4 assigned tasks in your domain to qualify for the certificate.",
    },
    {
        "question": "How do I submit my completed tasks?",
        "answer": "You need to upload your complete source code to GitHub in a public repository named 'CodeAlpha_ProjectName', post a video explanation on LinkedIn with the repo link, and submit everything via the provided official Submission Form.",
    },
    {
        "question": "Is this internship certificate free?",
        "answer": "Yes, upon successful completion of the required tasks within the deadline, CodeAlpha provides a completion certificate.",
    },
    {
        "question": "Can I get an extension on the task deadline?",
        "answer": "Deadlines are strictly monitored. It is highly recommended to complete and submit your assigned projects within the mentioned time frame.",
    },
]


# ==========================================
# 2. NLP PREPROCESSING FUNCTION
# ==========================================
def clean_text(text):
    """Tokenizes, cleans, removes punctuation, and converts text to lowercase."""
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])

    # Custom Stopwords List
    stopwords = {
        "is",
        "the",
        "a",
        "an",
        "are",
        "to",
        "for",
        "in",
        "on",
        "of",
        "what",
        "how",
        "do",
        "i",
        "you",
        "my",
        "with",
    }

    words = text.split()
    cleaned_words = [word for word in words if word not in stopwords]
    return " ".join(cleaned_words)


# ==========================================
# 3. STREAMLIT UI SETUP
# ==========================================
st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 FAQ Assistant Chatbot")
st.write(
    "Ask me anything about your CodeAlpha Internship or tasks! I will find the best match."
)
st.markdown("---")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your FAQ bot. How can I help you with your project or internship queries today?",
        }
    ]

# Display Past Chat Messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# ==========================================
# 4. CHATBOT CORE MATCHING LOGIC
# ==========================================
def get_bot_response(user_query):
    cleaned_user = clean_text(user_query)

    if not cleaned_user.strip():
        return "I didn't quite catch that. Could you please rephrase your question?"

    faq_questions = [faq["question"] for faq in FAQ_DATA]
    cleaned_faqs = [clean_text(q) for q in faq_questions]

    all_documents = cleaned_faqs + [cleaned_user]

    # Apply TF-IDF Vectorizer
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_documents)

    # Calculate Cosine Similarity
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]

    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]

    # Threshold check
    if highest_score > 0.25:
        return FAQ_DATA[best_match_idx]["answer"]
    else:
        return "Sorry, I couldn't find a perfect match for that in my FAQs dataset. Please try asking about 'deadlines', 'tasks', 'certificates', or 'GitHub submission'."


# ==========================================
# 5. HANDLE USER INPUT
# ==========================================
if user_input := st.chat_input("Type your question here..."):
    # User message
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Bot response
    bot_reply = get_bot_response(user_input)

    with st.chat_message("assistant"):
        st.write(bot_reply)
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})