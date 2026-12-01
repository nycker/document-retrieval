# Offline document retrieval demo

The project uses [sentence-transformers 6.3.0](https://pypi.org/project/sentence-transformers/6.3.0/) and requires Python 3.10 or newer. Setup installs Python packages from PyPI. Both the FastAPI demo and the default smoke test run on CPU without an LLM, an Ollama service, a Hugging Face account, or model downloads.

From this folder in PowerShell, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
```

If your Python installation cannot bootstrap `pip`, you can use `uv` with the same environment:

```powershell
python -m venv --without-pip .venv
uv --no-config --no-cache pip install --python .\.venv\Scripts\python.exe --default-index https://pypi.org/simple --only-binary :all: -r requirements.txt
```

## FastAPI demo

### Run with Docker

```powershell
docker build -t document-retrieval-demo .
docker run --rm -p 127.0.0.1:8001:8000 document-retrieval-demo
```

Open [the Docker demo](http://127.0.0.1:8001). The first build downloads the Python base image and CPU-only dependencies. The running container performs retrieval locally without model downloads.

### Run with Python

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Keep the server terminal running and open [the demo](http://127.0.0.1:8000) in your browser. Use the suggested question to search the sample help article, or select up to five UTF-8 `.txt` files (64 KiB each) and ask about their contents. The chat keeps questions and results on screen until you reload. Files are processed per search.

The demo illustrates the retrieval step of RAG. It shows the best excerpt directly from the source text and up to three ranked passages with filenames and similarity scores. The stars round the similarity to a five-star scale.

The page uses [Tailwind Play CDN](https://tailwindcss.com/docs/installation/play-cdn) and includes local fallback styles for offline use. The animated character reacts to file selection, question entry, and search results. It respects the browser's reduced-motion preference.

![Document Retrieval chat showing two questions about an uploaded library guide and their ranked source excerpts](retrieval-chat.jpg)

### How retrieval works

```mermaid
flowchart TD
    Request["Receive a question and optional files"] --> Files{"Files attached?"}
    Files -->|Yes| Upload["Validate and read UTF-8 text files"]
    Files -->|No| Sample["Use the built-in help article"]
    Upload --> Chunk["Split into passages of up to 620 characters"]
    Sample --> Chunk
    Chunk --> Tokens["Tokenize the question and passages and remove common words"]
    Tokens --> Overlap{"Any search terms in common?"}
    Overlap -->|No| Empty["Return no excerpt and an empty source list"]
    Overlap -->|Yes| Vectors["Encode word counts using a shared vocabulary"]
    Vectors --> Score["Calculate cosine similarity for each passage"]
    Score --> Rank["Rank positive scores and keep up to three passages"]
    Rank --> Result["Return the best original excerpt and its ranked sources"]
```

The vocabulary is built from the current question and passages. Each vector counts how often those words appear, so shared terms affect the score. Passage numbers start at 1 in each file, and the response reports how many passages were prepared for the search even when none match.

#### Retrieval settings

These defaults keep the CPU-only demo small. The chunk and batch sizes are starting points chosen for the demo, and neither was benchmarked as an optimum.

| Setting | Default | Why it is set this way |
| --- | --- | --- |
| `MAX_FILES` | `5` | Lets you search across several documents while limiting the total amount of text processed per request. |
| `MAX_FILE_BYTES` | `64 * 1024` (64 KiB) | Five files can contain up to 320 KiB of text. The separate 384 KiB request limit leaves room for the question and multipart form data. |
| `CHUNK_SIZE` | `620` characters | The app splits on paragraph breaks first, then wraps longer paragraphs. Short passages can give more focused matches but separate related sentences. Longer passages preserve more context but can dilute the word-overlap score. |
| `BATCH_SIZE` | `24` passages | Limits how many dense passage vectors the app builds at once. Each vector has one entry per word in the request's vocabulary. The app still scores every passage and ranks the results together. |

Adjust `CHUNK_SIZE` when comparing which passages come back. Adjust `BATCH_SIZE` when measuring memory use or search speed.

### Try a sample upload

Select **Download sample .txt** on the main page or open [sample_library.txt](sample_library.txt) here. Upload the file and try these questions. All four were verified against the sample file.

| Question | Expected result |
| --- | --- |
| How many times can I renew a book? | Passage 1 · Up to two times |
| How far in advance can I reserve a study room? | Passage 2 · Up to seven days |
| How much does color printing cost? | Passage 3 · 50 cents per page |
| Is there a swimming pool? | No matching passage |

To call the same endpoint directly, use **API docs** on the main page or send multipart form data with `question` and optional `files` fields. Use port `8001` in these examples if you started the app with Docker:

```powershell
curl.exe -F 'question=How do I reset my password?' http://127.0.0.1:8000/api/ask
curl.exe -F 'question=What is the refund deadline?' -F 'files=@policy.txt' http://127.0.0.1:8000/api/ask
```

## Sentence Transformers use cases

These applications typically use trained models. The demo above uses word overlap to illustrate retrieval.

- **Internal and e-commerce search.** Find relevant products or knowledge-base articles even when a query uses synonyms, and handle common typos with a model suited to the task.
- **Enterprise RAG systems.** Convert millions of internal documents into vectors and index them for fast search. Pass the relevant passages to a language model as context for its answer.
- **Clustering and deduplication.** Detect duplicate support tickets, find similar news articles, or group customer reviews by topic.
- **Recommendation systems.** Suggest articles, products, or courses similar to the item a user is currently viewing.
- **Reranking.** Use a Cross-Encoder from Sentence Transformers to score the initial search results against the query. Pass the highest-ranked passages to the language model.

## Original smoke test

```powershell
.\.venv\Scripts\python.exe smoke_test.py
```

The default run uses a five-word vocabulary to produce three embeddings, prints their similarity scores, and checks that sentences sharing words score higher. This tests encoding and similarity through the package. The scores measure word overlap.

To exercise a pretrained model, pass an existing, complete SentenceTransformer folder containing `modules.json` and its model and tokenizer files. The script loads local files only.

```powershell
.\.venv\Scripts\python.exe smoke_test.py --model-dir "C:\path\to\saved-model"
```
