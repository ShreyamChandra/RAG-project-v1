# Python RAG customer support

This is python code for the RAG application

LLM model: Google Genai(Free tier)
Vector Database: Pinecone (new Document Schema)

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="your-openai-key"
export PINECONE_API_KEY="your-pinecone-key"
python main_gemini.py "What is the return policy?"
```


Credits: Tutorial provided by CoderArmy has been instrumental in building this RAG Project