
import os
import json
import csv
import datetime
import random
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity


# Get project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# Load intents dataset
file_path = os.path.join(BASE_DIR, "intents.json")

with open(file_path, "r", encoding="utf-8") as file:
    intents = json.load(file)


# Prepare training data
tags = []
patterns = []

for intent in intents:
    for pattern in intent["patterns"]:
        tags.append(intent["tag"])
        patterns.append(pattern)


# Train chatbot model
vectorizer = TfidfVectorizer()

clf = LogisticRegression(
    random_state=0,
    max_iter=10000
)

X = vectorizer.fit_transform(patterns)
y = tags

clf.fit(X, y)


# CSV conversation history
CSV_FILE = os.path.join(BASE_DIR, "chat_log.csv")


# Fallback response
FALLBACK_RESPONSE = (
    "Sorry, I couldn't understand that. "
    "Please try asking something else."
)


# Similarity threshold
SIMILARITY_THRESHOLD = 0.70


# Create CSV file
def create_csv():

    if not os.path.exists(CSV_FILE):

        with open(
            CSV_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as csvfile:

            csv_writer = csv.writer(csvfile)

            csv_writer.writerow(
                ["User Input", "Chatbot Response", "Timestamp"]
            )


# Chatbot response function
def chatbot(input_text):

    input_text = input_text.strip()
    normalized_input = input_text.lower().strip(" .,!?")

    greeting_responses = {
        "good morning": "Good morning! How can I help you?",
        "good afternoon": "Good afternoon! How can I help you?",
        "good evening": "Good evening! How can I help you?"
    }

    if normalized_input in greeting_responses:
        return greeting_responses[normalized_input]

    # Reject empty input
    if not input_text:
        return FALLBACK_RESPONSE

    # Convert input into TF-IDF vector
    input_vector = vectorizer.transform([input_text])

    # Reject inputs with no matching training vocabulary
    if input_vector.nnz == 0:
        return FALLBACK_RESPONSE

    # Compare input against all trained patterns
    similarities = cosine_similarity(
        input_vector,
        X
    )[0]

    # Find the closest matching pattern
    best_match_index = similarities.argmax()
    max_similarity = similarities[best_match_index]

    # Reject unrelated messages
    if max_similarity < SIMILARITY_THRESHOLD:
        return FALLBACK_RESPONSE

    # Get tag of the closest matching pattern
    predicted_tag = tags[best_match_index]

    # Collect responses for the matching intent
    responses = []

    for intent in intents:

        if intent["tag"] == predicted_tag:
            responses.extend(intent["responses"])

    # Return matching response
    if responses:
        return random.choice(responses)

    return FALLBACK_RESPONSE


# Main Streamlit application
def main():

    st.title("Intents of Chatbot Using NLP")

    create_csv()

    menu = [
        "Home",
        "Conversation History",
        "About"
    ]

    choice = st.sidebar.selectbox(
        "Menu",
        menu
    )

    # Home page
    if choice == "Home":

        st.write(
            "Welcome to the Chatbot. "
            "Please ask your queries and press enter!"
        )

        user_input = st.text_input("You:")

        if user_input:

            response = chatbot(user_input)

            st.text_area(
                "Chatbot:",
                value=response,
                height=120
            )

            timestamp = datetime.datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            with open(
                CSV_FILE,
                "a",
                newline="",
                encoding="utf-8"
            ) as csvfile:

                csv_writer = csv.writer(csvfile)

                csv_writer.writerow(
                    [user_input, response, timestamp]
                )

            if response.lower() in [
                "goodbye",
                "bye",
                "take care"
            ]:

                st.write(
                    "Thank you for chatting with me. "
                    "Have a great day!"
                )

    # Conversation history
    elif choice == "Conversation History":

        st.header("Conversation History")

        with open(
            CSV_FILE,
            "r",
            encoding="utf-8"
        ) as csvfile:

            csv_reader = csv.reader(csvfile)

            next(csv_reader, None)

            for row in csv_reader:

                if len(row) >= 3:

                    st.text(f"User: {row[0]}")
                    st.text(f"Chatbot: {row[1]}")
                    st.text(f"Timestamp: {row[2]}")

                    st.markdown("---")

    # About page
    elif choice == "About":

        st.write(
            "The goal of this project is to showcase "
            "a chatbot built using Python and "
            "Natural Language Processing."
        )

        st.subheader("Project Overview")

        st.write("""
        The project is divided into two parts:

        1. NLP techniques and Logistic Regression are used
           to train the chatbot on labeled intents and patterns.

        2. Streamlit is used to build a web-based chatbot
           interface that allows users to input text
           and receive responses.
        """)

        st.subheader("Dataset")

        st.write("""
        The dataset contains labeled intents and patterns.

        - Intents: Categories of user queries.
        - Patterns: Example sentences used to train the chatbot.
        - Responses: Replies associated with each intent.
        """)

        st.subheader("Streamlit Chatbot Interface")

        st.write(
            "The interface allows users to enter text and "
            "receive responses generated by the NLP model."
        )

        st.subheader("Conclusion")

        st.write(
            "This project demonstrates a chatbot using NLP "
            "and Logistic Regression with a Streamlit web interface. "
            "It can be extended by adding more training data "
            "and advanced NLP techniques."
        )


if __name__ == "__main__":
    main()
