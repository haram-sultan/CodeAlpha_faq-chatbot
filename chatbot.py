from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from faqs import faqs
from preprocessing import clean_text

# Prepare FAQ questions
questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# Preprocess questions
cleaned_questions = [clean_text(q) for q in questions]

# Convert text to vectors
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(cleaned_questions)


def get_response(user_input):
    user_input_clean = clean_text(user_input)

    user_vector = vectorizer.transform([user_input_clean])

    similarity = cosine_similarity(user_vector, faq_vectors)

    index = similarity.argmax()
    score = similarity[0][index]

    if score < 0.2:
        return "Sorry, I couldn't understand your question."

    return answers[index]


# Chat loop
print("🤖 FAQ Chatbot is running! Type 'exit' to stop.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    response = get_response(user_input)
    print("Bot:", response)