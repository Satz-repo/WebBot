# streamlit_app.py
import streamlit as st
from WebSearchTool import fetch_website_text, chunk_text, create_vector_store, build_qa_chain


st.set_page_config(page_title="Web Summary QA", layout="centered")

st.title("WebSummary QA — Enter a URL and ask a question")

st.markdown(
    "Enter a webpage URL and a natural-language question. The app will fetch the page, create embeddings, build a FAISS vector store, and answer the question using the existing Azure OpenAI setup in `web_chat.py`.")

url = st.text_input("Page URL", value="https://www.carwale.com/mahindra-cars/xuv700/price-in-chennai/")
question = st.text_input("Question", value="What is the price of Mahindra XUV700 top end in Chennai?")



@st.cache_resource
def build_store_for_url(target_url: str):
    """Fetch page, chunk text and build a FAISS vector store. Cached by URL."""
    text = fetch_website_text(target_url)
    if not text:
        return None
    chunks = chunk_text(text)
    vectorstore = create_vector_store(chunks)
    return vectorstore


if st.button("Ask"):
    if not url:
        st.error("Please enter a URL")
    elif not question:
        st.error("Please enter a question")
    else:
        with st.spinner("Fetching page and building vector store (this may take a while)..."):
            vectorstore = build_store_for_url(url)

        if vectorstore is None:
            st.error("Failed to fetch or process the page. Check the URL and your network.")
        else:
            try:
                qa_chain = build_qa_chain(vectorstore)
                with st.spinner("Running QA chain..."):
                    answer = qa_chain.invoke(question)

                st.subheader("Answer")
                st.write(answer)

                with st.expander("Debug / Details"):
                    st.write("URL:", url)
                    st.write("Question:", question)
            except Exception as e:
                st.exception(e)
