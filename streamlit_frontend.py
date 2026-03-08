import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage

st.title("LangGraph Chatbot")

if "message_history" not in st.session_state:
    st.session_state.message_history = []

for msg in st.session_state.message_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Type your message")

if user_input:
    st.session_state.message_history.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": "1"}}

    result = chatbot.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config
    )

    ai_response = result["messages"][-1].content

    st.session_state.message_history.append(
        {"role": "assistant", "content": ai_response}
    )

    with st.chat_message("assistant"):
        st.markdown(ai_response)