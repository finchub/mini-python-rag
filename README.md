![Screenshot](screenshot.png)

## single file mini RAG

This barebone and minimal RAG can be fed a text or markdown file which is vectorized in an in memory store at build time. The given example is the town rösrath's Wikipedia page.

To use it, create an .env file with a `OPENAI_API_KEY` variable. Install the imported dependencies via pip and run `streamlit run main.py`.

The chat interface is running on localhost port `8501`.

