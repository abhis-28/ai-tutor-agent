# AI Tutor Agent

A Streamlit-based AI tutor using Groq models, LangGraph, document processing, local semantic retrieval (Sentence Transformers + FAISS), question generation, grading, hints, feedback and a mastery loop.

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Set your Groq API key as an environment variable:

   **PowerShell**
   ```powershell
   $env:GROQ_API_KEY="your_groq_api_key"
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

The embedding model `all-MiniLM-L6-v2` is downloaded the first time it is needed. The local LLM response cache is stored in `tutor_llm_cache.sqlite3`; it is excluded from Git.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`.
4. Add the secret in **App settings → Secrets**:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```

5. Deploy.

## Notes

- Never commit `.env`, `.streamlit/secrets.toml`, API keys, learner records, or local cache/database files.
- OCR for scanned PDFs and images requires the Tesseract executable to be installed on the host. Streamlit Community Cloud may need an OS package configuration (for example `packages.txt`) to install Tesseract.
- First deployment may take longer because Python dependencies and the sentence-transformer model need to be installed/downloaded.
- Confirm the app works locally before deploying. Check Streamlit logs if deployment fails.
