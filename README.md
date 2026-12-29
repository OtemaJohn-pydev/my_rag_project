# Patience Kiare Assistant
 
## Project overview
 
Patience Kiare Assistant is a web app that answers questions about your own books.
You upload `.txt` files, ask a question, and get an answer labelled with its source:
 
- **From your book:** based on passages found in an uploaded file.
- **From the Groq model:** not found in the passages, so answered from general knowledge.
 
| Part | Tool |
|---|---|
| Web interface | Streamlit |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | ChromaDB default model (`all-MiniLM-L6-v2`), free |
| Vector database | ChromaDB |
| Language model | Groq (`llama-3.3-70b-versatile`), free plan with limits |
| Packaging | uv and Docker |
 
## Why RAG matters
 
A language model on its own does not know the contents of your files, and it can
give confident but wrong answers. Retrieval Augmented Generation (RAG) first
searches your documents, then gives the relevant passages to the model. This:
 
- grounds answers in your own material
- lets you check where an answer came from
- adds new knowledge without retraining a model
- sends only a few passages per question instead of a whole book
 
RAG reduces mistakes but does not remove them, so check important answers.
 
## How it works
 
    Upload -> chunk -> embed -> store in ChromaDB
    Question -> search 5 closest chunks -> Groq -> answer with source label
 
## How I built it
 
1. Created the project with `uv init` and added the packages with `uv add`.
2. Experimented with chunking in a notebook (600 characters, 100 overlap).
3. Stored the chunks in ChromaDB running in Docker.
4. Tested search on its own before adding a language model.
5. Connected Groq and told it to answer from the retrieved passages.
6. Built the Streamlit interface with instructions for the user.
7. Added multiple book uploads and source labels.
8. Put the app and database in Docker.
 
Problem solved along the way: `tokenizers` 1.0 broke ChromaDB's embedding model,
so the project pins `tokenizers<1.0`.
 
## Setup
 
You need [uv](https://docs.astral.sh/uv/), Docker and a key from
https://console.groq.com/keys. Create a `.env` file:
 
    GROQ_API_KEY=your_key_here
    GROQ_API_MODEL=GROQ_MODEL
 
Never commit this file.
 
## Run on your computer
 
    uv sync
    docker compose up -d chroma
    uv run streamlit run main.py
 
## Run fully in Docker
 
    docker compose up -d --build
 
Open http://localhost:8501. Stop with `docker compose down`.
 
### How Docker is used
 
- `Dockerfile.vercel` builds the app image and downloads the embedding model.
- `docker-compose.yml` runs two containers: `chroma` (database) and `app`.
- The app reaches the database by the service name `chroma`.
- The `chroma_data` volume keeps uploaded books between restarts.
 
## Deploy to Vercel (free Hobby plan)
 
Vercel builds `Dockerfile.vercel` with its Container Runtime, which is in beta.
It does not run `docker-compose.yml`, so the app uses a built-in database there.
 
1. Push the project to GitHub. Check that `.env` and book files are not included.
2. Sign in at https://vercel.com with GitHub.
3. Choose **Add New > Project** and import the repository.
4. Add these environment variables:
 
   | Name | Value |
   |---|---|
   | `GROQ_API_KEY` | GROQ_API_Key |
   | `GROQ_API_MODEL` | `GROQ_MODEL` |
   | `CHROMA_HOST` | `embedded` |
   | `PORT` | `8501` |
 
5. Click **Deploy**, then open the link Vercel gives you.
6. If it fails, read the build and runtime logs.
 
### Limits on Vercel
 
- **Uploaded books are temporary.** They are lost when the app scales down after
  a quiet period, and the chat may reset if the connection drops.
- Keep each upload under about 4 MB.
- The library is shared by visitors using the same instance.
- Anyone with the link can use your Groq allowance.
- The Hobby plan is for personal, non-commercial use.
 
To keep books permanently, the database would need to be hosted separately.
 
## References
 
- https://vercel.com/docs/functions/runtimes/container
- https://vercel.com/changelog/websocket-support-is-now-generally-available
 