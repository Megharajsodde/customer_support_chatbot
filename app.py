
import streamlit as st
from customer_response_bot import app

st.set_page_config(
    page_title="Customer AI Support",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Customer Support")
st.caption("Your intelligent customer support assistant")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "order_id" not in st.session_state:
    st.session_state.order_id = ""

# Sidebar
with st.sidebar:
    st.title("ShopEase Support")
    st.write("AI-powered customer assistance.")

   

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input("Describe your issue...")

if user_input:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                result = app.invoke({
                    "order_id": st.session_state.order_id,
                    "customer_complain": user_input
                })

                # Get only final response
                response = result.get(
                    "final_response",
                    result.get("resolution_generator", "")
                )

                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")
