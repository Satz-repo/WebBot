import os
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from openai import AzureOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Azure OpenAI
llm = AzureChatOpenAI(
    openai_api_version=os.getenv("AZURE_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY")
)

def fetch_website_text(url):
    """Fetch and clean text content from a URL"""
    try:
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        # remove scripts and style tags
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(separator="\n")
    except Exception as e:
        print(f"Error fetching URL test: {str(e)}")
        return None

def chunk_text(text):
    """Split text into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_text(text)

def create_vector_store(chunks):
    """Create a vector store from text chunks"""
    # Print current Azure OpenAI configuration for debugging
    print("\nAzure OpenAI Configuration:")
    print(f"API Version: {os.getenv('AZURE_API_VERSION')}")
    print(f"Endpoint: {os.getenv('AZURE_ENDPOINT')}")
    print(f"Chat Model Deployment: {os.getenv('AZURE_DEPLOYMENT_NAME')}")
    print(f"Embedding Deployment: {os.getenv('AZURE_EMBEDDING_DEPLOYMENT_NAME', 'text-embedding-ada-002')}\n")
    
    embeddings = AzureOpenAIEmbeddings(
        deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT_NAME", "text-embedding-ada-002"),
        openai_api_version=os.getenv("AZURE_API_VERSION"),
        azure_endpoint=os.getenv("AZURE_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY")
    )
    return FAISS.from_texts(chunks, embeddings)

def build_qa_chain(vectorstore):
    """Build a question-answering chain"""
    # Create the prompt template
    template = """Answer the question based only on the following context:

    {context}

    Question: {question}
    Answer: """
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Build the chain
    chain = (
        {"context": vectorstore.as_retriever(), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain

if __name__ == "__main__":
    url = "https://www.carwale.com/mahindra-cars/xuv700/price-in-chennai/"
    question = "What is the price of Mahindra XUV700 top end in Chennai?"

    print("\nFetching and processing content...\n")
    text = fetch_website_text(url)
    
    if text:
        print("Chunking text and creating vector store...")
        chunks = chunk_text(text)
        vectorstore = create_vector_store(chunks)
        
        print("Building QA chain...")
        qa_chain = build_qa_chain(vectorstore)
        
        print("\nAsking question:", question)
        result = qa_chain.invoke(question)
        print("\nAnswer:", result)

