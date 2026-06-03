import os

import streamlit as st

from dotenv import load_dotenv

# Load environment variables before importing modules that depend on them
load_dotenv()

from langchain_core.messages import HumanMessage

from graph import graph


# -----------------------
# ENV
# -----------------------


# -----------------------
# PAGE
# -----------------------

st.set_page_config(
    page_title="RAG Assistant",
    layout="wide"
)

st.title("RAG Assistant")

# -----------------------
# SESSION
# -----------------------

if "thread_id" not in st.session_state:

    st.session_state.thread_id = "user_1"

if "messages" not in st.session_state:

    st.session_state.messages = []

# -----------------------
# SHOW HISTORY
# -----------------------

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["content"])

# -----------------------
# INPUT
# -----------------------

query = st.chat_input(
    "Ask Something..."
)

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):

        st.markdown(query)

    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        }
    }

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=query
                )
            ]
        },
        config=config
    )

    answer = result["messages"][-1].content

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    with st.chat_message("assistant"):

        st.markdown(answer)