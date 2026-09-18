# FDA Drug Label RAG Assistant

A Retrieval-Augmented Generation assistant that answers questions about drug
interactions, dosing, contraindications, and warnings -- grounded strictly in
official FDA drug label content, with citations and an explicit "not found"
fallback instead of guessing.

Built as a healthcare-domain portfolio project: this is the kind of
high-trust, hallucination-sensitive RAG use case (dosing, contraindications,
drug interactions) that enterprise healthcare IT vendors build for clinical
and pharmacy systems.

## Why this domain

Generic RAG demos (chat with a PDF, Q&A over blog posts) don't stress-test a
pipeline the way clinical drug data does. Dosing, contraindications, and
interaction warnings are exactly where an ungrounded RAG system is
dangerous -- a wrong answer isn't a minor inconvenience, it's a patient
safety issue. This project is deliberately designed around **grounding and
refusal**, not just retrieval quality:

- Every answer must cite which drug label and section it came from.
- If retrieval doesn't find a relevant match, the system returns a fixed
  "not found -- consult a pharmacist" message and never calls the generator
  at all, so there's no chance for the model to fill the gap with
  plausible-sounding but ungrounded text.
- The system prompt explicitly forbids the model from using outside
  knowledge, even when it's confident that knowledge is correct.

## Architecture

```
data/raw_labels/*.md    Structured FDA drug labels (sourced from DailyMed, NIH/NLM)
        |
src/ingest.py           Chunk by label section (Indications, Contraindications,
        |                Warnings, Drug Interactions, Dosage, etc.), build a
        |                TF-IDF vector index over chunks
        v
data/processed/         Persisted vectorizer + matrix + chunk metadata
        |
src/retrieve.py         Cosine-similarity search, top-k chunks, similarity
        |                threshold for "no relevant match" fallback
        v
src/generate.py          Builds a grounded prompt from retrieved chunks,
        |                calls the Groq API (GPT-OSS 120B), enforces citation + refusal rules
        v
src/app.py (Streamlit)  Chat UI, shows retrieved sources per answer
src/cli.py              Command-line alternative for quick testing
```

## Data source and licensing

Drug label content is sourced from **DailyMed** (dailymed.nlm.nih.gov), the
NIH/NLM's official public repository of FDA-approved drug labeling. This is
government-hosted regulatory content, safe to index for a demo/portfolio
project. Each file in `data/raw_labels/` includes the source URL. The
corpus here is a **curated, condensed subset** of each label's key sections
(Indications, Contraindications, Warnings, Drug Interactions, Dosage,
Adverse Reactions) rather than the full raw label -- this keeps chunks
focused and makes the retrieval/generation behavior easier to evaluate and
explain in an interview.

Current corpus (6 drugs spanning distinct classes, chosen so cross-drug
interaction questions are meaningful):

| Drug | Class |
|---|---|
| Metformin | Antidiabetic (biguanide) |
| Atorvastatin | Statin (HMG-CoA reductase inhibitor) |
| Warfarin | Anticoagulant (vitamin K antagonist) |
| Lisinopril | ACE inhibitor (antihypertensive) |
| Sertraline | SSRI antidepressant |
| Amoxicillin | Penicillin-class antibiotic |

This deliberately creates real interaction questions the labels support,
e.g. "Is amoxicillin safe to take with warfarin?" (amoxicillin's label
discusses anticoagulant monitoring) or "Can atorvastatin be taken with
clarithromycin?" (atorvastatin's label specifies a 20mg dose cap).

## Why TF-IDF instead of a neural embedding model

This project was built in a network-restricted sandbox that could not
download model weights (no access to huggingface.co) or call an external
embeddings API. Rather than fake it, the retrieval layer uses
**TF-IDF + cosine similarity** (scikit-learn), which:

- Requires zero external downloads or API calls -- fully reproducible offline.
- Is a legitimate, classical vector-search technique, not a toy -- easy to
  explain and defend in an interview ("why not embeddings?" has a real answer).
- Has a known, honest limitation: with a small corpus (49 chunks) and short
  documents, ranking can be noisy when a query mentions multiple drugs by
  name (see "Known limitations" below).

**Production swap path** (documented for exactly this conversation in an
interview): replace `TfidfVectorizer` in `src/ingest.py` with
`sentence-transformers` (e.g. `all-MiniLM-L6-v2`) or Azure OpenAI's
`text-embedding-3-small`, and swap the in-memory matrix for a real vector
database (Chroma, FAISS, or **Azure AI Search** -- directly relevant if
targeting an Azure-stack healthcare IT role). The retrieval interface
(`Retriever.retrieve()`) is written so this swap only touches `ingest.py`
and the top of `retrieve.py`.

## Why Groq (with an Azure OpenAI note)

Generation calls **Groq's** OpenAI-compatible chat completions API
(`https://api.groq.com/openai/v1/chat/completions`) directly via `requests`
-- no SDK dependency, model set via the `GROQ_MODEL` env var (default
`openai/gpt-oss-120b`). Groq runs
open models on its own custom LPU hardware, which gives very low-latency,
high-throughput inference -- a good demo point alongside the
grounding/citation behavior (fast token generation, not just "it works").

To swap to **Azure OpenAI** (relevant if targeting a role that uses Azure
Cognitive Services / Azure OpenAI specifically): replace `call_llm()` in
`src/generate.py` with a call to your Azure OpenAI chat completions
endpoint -- the request/response shape is nearly identical since both are
OpenAI-compatible chat completions APIs. The rest of the pipeline -- prompt
construction, citation formatting, the "not found" fallback -- is
provider-agnostic and doesn't need to change either way.

## Setup

**Windows note:** if you have multiple Python versions installed, `pip install`
and the standalone `streamlit` command can silently resolve to *different*
Python installs, causing a `ModuleNotFoundError` even after a successful
`pip install`. Avoid this entirely with a dedicated virtual environment:

```powershell
# Check which Python versions you have
py -0

# Create and activate a venv (pick the version that matches your install)
py -3.14 -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

# Build the vector index from data/raw_labels/
python src/ingest.py

# Quick CLI test (get a free key at https://console.groq.com/keys)
$env:GROQ_API_KEY="gsk_..."
python src/cli.py "Can I take metformin with furosemide?"

# Full chat UI -- use "python -m streamlit" (not just "streamlit") to
# guarantee it uses the same interpreter/venv as everything above
python -m streamlit run src/app.py
```

macOS/Linux equivalent:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/ingest.py
export GROQ_API_KEY=gsk_...
python src/cli.py "Can I take metformin with furosemide?"
python -m streamlit run src/app.py
```

## Known limitations / honest trade-offs

- **TF-IDF ranking noise on multi-drug queries.** When a question mentions
  two drug names (e.g. "atorvastatin with clarithromycin"), TF-IDF can rank
  a chunk from a third, unrelated drug slightly higher if it happens to
  mention both terms in passing. The correct chunks still land in the
  top-5 in testing, so the generator has what it needs, but top-1 precision
  isn't perfect. Documented rather than hidden -- a neural embedding model
  would likely handle this better by capturing semantic similarity instead
  of pure term overlap.
- **Small, curated corpus.** 6 drugs / 49 chunks is enough to demonstrate
  the architecture and grounding behavior, not a production-scale drug
  database. Extending the corpus is just a matter of adding more
  `data/raw_labels/*.md` files in the same structured format and re-running
  `ingest.py`.
- **Condensed label sections, not full raw labels.** Full FDA labels contain
  extensive pharmacokinetic tables, clinical trial data, and legal
  boilerplate not needed for an interaction/dosing Q&A assistant. The
  condensed sections here preserve every clinically actionable statement
  (interactions, contraindications, dosing, warnings) while staying
  chunk-friendly.

## Interview talking points this project supports

- Why grounding + explicit refusal matters more than raw retrieval recall
  in a high-trust domain.
- A concrete example of catching and explaining a retrieval-quality bug
  (TF-IDF ranking dilution from repeated drug-class boilerplate text) rather
  than just claiming the system "works."
- A clear, already-thought-through path from this prototype to a
  production Azure-stack version (Azure OpenAI embeddings + Azure AI Search
  + Azure OpenAI generation).
