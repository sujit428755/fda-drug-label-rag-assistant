"""
Generation module for the FDA Drug Label RAG Assistant.

Builds a grounded prompt from retrieved label chunks and calls Groq's
OpenAI-compatible chat completions API directly via `requests`, so this
project has no hard dependency on any provider SDK. Groq runs open models
(Llama, etc.) on its custom LPU hardware, giving very low-latency
inference -- a nice demo point (fast token generation) on top of the
grounding/citation behavior. Swap to Azure OpenAI or Claude by replacing
`call_llm()` with a call to that provider's endpoint -- the rest of the
pipeline (retrieval, prompt construction, citation formatting) is
provider-agnostic.

Design choices that map directly to "mitigating hallucinations" /
"high-trust AI solutions":
  1. The model is instructed to answer ONLY from the provided label
     excerpts, and to explicitly say when the answer isn't in the
     retrieved context, rather than guessing.
  2. Every claim must be tagged with which drug label + section it came
     from, so a clinician-user can verify against the source.
  3. If retrieval finds nothing above the similarity threshold, generation
     is skipped entirely and a fixed "not found" message is returned --
     the model never gets a chance to hallucinate from a near-empty
     context window.
"""
import os
import requests

from retrieve import Retriever, RetrievedChunk

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# Model is env-configurable so provider deprecations are a config change, not a
# code change. llama-3.3-70b-versatile was decommissioned 2026-08-16; Groq's
# recommended replacement is openai/gpt-oss-120b (or qwen/qwen3.6-27b).
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

SYSTEM_PROMPT = """You are a clinical drug-information assistant. You answer questions \
ONLY using the FDA drug label excerpts provided in the user's message under \
"RETRIEVED LABEL EXCERPTS". Rules:

1. Do not use outside knowledge about drugs, even if you are confident it is correct. \
If the retrieved excerpts do not contain the answer, say clearly: \
"I couldn't find this in the provided drug labels -- please consult a pharmacist or the full prescribing information." \
Do not guess or fill gaps from general knowledge.
2. Every factual claim must be attributable to a specific excerpt. Reference the drug \
name and section in parentheses after each claim, e.g. "(Metformin, Drug Interactions)".
3. If excerpts from two different drugs both discuss a potential interaction between \
them, synthesize both sides and flag the interaction clearly.
4. If the excerpts show conflicting information, state the conflict explicitly instead \
of picking one side silently.
5. Never provide a specific dosing recommendation for an individual patient -- report \
what the label says about dosing/populations, and recommend confirming with a \
prescriber or pharmacist for individual care decisions.
6. Keep answers concise and structured. Use short paragraphs or bullet points.
"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(
            f"--- {c.drug} | Section: {c.section} (relevance {c.score:.2f}) ---\n{c.text}"
        )
    return "\n\n".join(blocks)


def call_llm(system: str, user_message: str, api_key: str | None = None) -> str:
    """Call Groq's chat completions API. Requires network + GROQ_API_KEY.

    This will fail with a connection error in network-restricted sandboxes;
    run it locally (or wherever you have outbound internet access) with a
    real API key set in the GROQ_API_KEY environment variable. Get a key at
    https://console.groq.com/keys
    """
    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No API key found. Set the GROQ_API_KEY environment variable, "
            "or pass api_key= explicitly."
        )
    resp = requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "content-type": "application/json",
        },
        json={
            "model": MODEL,
            "max_tokens": 1000,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def answer_question(query: str, retriever: Retriever, top_k: int = 5, api_key: str | None = None) -> dict:
    """Full RAG turn: retrieve -> (maybe) generate -> return answer + sources."""
    hits = retriever.retrieve(query, top_k=top_k)

    if not hits:
        return {
            "answer": (
                "I couldn't find this in the provided drug labels -- please consult "
                "a pharmacist or the full prescribing information."
            ),
            "sources": [],
            "grounded": False,
        }

    context = format_context(hits)
    user_message = (
        f"RETRIEVED LABEL EXCERPTS:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        "Answer using only the excerpts above, following the system rules."
    )

    answer_text = call_llm(SYSTEM_PROMPT, user_message, api_key=api_key)

    return {
        "answer": answer_text,
        "sources": [
            {"drug": h.drug, "section": h.section, "score": h.score, "url": h.source_url}
            for h in hits
        ],
        "grounded": True,
    }


if __name__ == "__main__":
    retriever = Retriever()
    q = "Can atorvastatin be taken with clarithromycin, and if so at what dose limit?"
    result = answer_question(q, retriever)
    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:")
    for s in result["sources"]:
        print(" -", s["drug"], "::", s["section"], f"(score {s['score']:.2f})")
