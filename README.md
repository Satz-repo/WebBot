# Web Search Tool

A Python-based web search tool that uses Azure OpenAI and LangChain to fetch, process, and answer questions about web content.

## Features
- Web scraping using BeautifulSoup4
- Text processing with LangChain
- Vector storage using FAISS
- Question answering using Azure OpenAI

## Requirements
- Python 3.x
- Required packages are listed in `requirements.txt`

## Setup
1. Clone the repository
2. Install required packages:
   ```
   pip install -r requirements.txt
   ```
3. Create a `.env` file with your Azure OpenAI credentials:
   ```
   AZURE_API_VERSION=your_api_version
   AZURE_ENDPOINT=your_endpoint
   AZURE_DEPLOYMENT_NAME=your_deployment_name
   AZURE_OPENAI_API_KEY=your_api_key
   AZURE_EMBEDDING_DEPLOYMENT_NAME=your_embedding_deployment_name
   ```

## Usage
Run the script with:
```python
python WebSearchTool.py
```

The script will fetch content from the specified URL and answer questions based on the content.