# PDF Assistant

A lightweight Retrieval-Augmented Generation (RAG) app for asking questions about a PDF. Upload a document, index its text, and get English answers grounded in relevant passages with page references.

## Features

- Upload and process text-based PDF files.
- Extract text page by page and split it into overlapping chunks.
- Create multilingual embeddings with Sentence Transformers.
- Store and retrieve chunks with ChromaDB.
- Generate answers from the most relevant PDF passages through OpenRouter's free-model router.
- Include page citations and refuse unrelated or unsupported questions through prompt-based grounding rules.
- Keep the API key outside source code using a local `.env` file or Streamlit Cloud Secrets.
- Provide a Streamlit interface for uploading, indexing, asking questions, and reviewing source passages.

## How it works

```text
PDF upload
   ↓
Extract page text with pypdf
   ↓
Split text into overlapping chunks
   ↓
Create embeddings with Sentence Transformers
   ↓
Save chunks and embeddings in ChromaDB
   ↓
Embed the question and retrieve the five nearest chunks
   ↓
Send the question and retrieved excerpts to OpenRouter
   ↓
Show an English answer with PDF page references
```

The app uses the multilingual `paraphrase-multilingual-MiniLM-L12-v2` embedding model. Answer generation uses the OpenAI-compatible API client pointed at OpenRouter with the `openrouter/free` model route.

## Tech stack

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- ChromaDB
- OpenRouter API
- `python-dotenv`

## Requirements

- Python 3.12 recommended for Streamlit Community Cloud deployment.
- An OpenRouter API key.
- Internet access on first run to download the embedding model and to call OpenRouter.

## Run locally

From the project root, create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
```

Start the app:

```bash
streamlit run app.py
```

Keep `.env` private. The repository's `.gitignore` excludes it, along with the virtual environment and local ChromaDB data.

## Use the app

1. Upload a PDF in the sidebar.
2. Select **Index this PDF** and wait for indexing to finish.
3. Enter a question and select **Get answer**.
4. Open **View source excerpts** to inspect the passages used for the answer.

Indexing may take longer the first time because the embedding model must be downloaded.

## Deploy to Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `.gitignore`, and `README.md` to a GitHub repository.
2. Do not push `.env`, `venv/`, `.venv/`, or `chroma_db/`.
3. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from the repository and choose `app.py` as the entrypoint.
4. In the app's **Advanced settings → Secrets**, add:

   ```toml
   OPENROUTER_API_KEY = "your_openrouter_api_key"
   ```

5. Select Python 3.12 and deploy.

See Streamlit's guides for [deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), and [secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Data and privacy

- PDF text extraction, embedding, and vector search run in the app process.
- For answer generation, the question and up to five retrieved PDF excerpts are sent to OpenRouter. The full PDF is not sent as the prompt.
- Keep API credentials in `.env` locally or in Streamlit Cloud Secrets. Never commit credentials to Git.
- On Streamlit Community Cloud, local file storage is not guaranteed to persist. A restart may require uploading and indexing the PDF again.

## Current limitations

- Scanned PDFs without selectable text are not supported; OCR is not included.
- The app indexes one PDF at a time. Indexing another PDF replaces the previous local collection.
- Answers depend on the retrieved passages and the selected free model. Free model availability and rate limits can change.
- Page citations are generated from retrieved chunk metadata and should be checked against the source PDF for important work.

## Project structure

```text
.
├── app.py              # Streamlit app and RAG pipeline
├── requirements.txt    # Python dependencies
├── .gitignore          # Excludes secrets, virtual environments, and local vector data
└── README.md
```
