"""Autonomous knowledge extraction from the legacy paper corpus.

This module reproduces the Retrieval-Augmented-Generation (RAG) pipeline of
GPT-Micro:

1. Parse the PDF corpus into markdown chunks with LlamaParse (cached to a pickle).
2. Build a vector index with OpenAI ``text-embedding-3-small`` embeddings.
3. Re-rank the top chunks with a BGE reranker and query the LLM to summarise the
   qualitative state-microstructure relationship ("retrieved information").

The heavy objects (index, query engine) are built once and reused across the
50 initial hypotheses and every refinement round.
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import openai

from config import (
    EMBED_MODEL,
    LLAMA_CLOUD_API_KEY,
    LLM_MODEL,
    RERANK_MODEL,
    RERANK_TOP_N,
    require_openai_key,
)

PARSING_INSTRUCTION = (
    "The provided documents are on a nanowire or nanoparticle sintering process. "
    "Use them to find information about the requested variables and their relation. "
    "We also want to use this information to derive equations, so if there exist "
    "some equations also retrieve them."
)


def load_or_parse_corpus(pdf_dir, cache_file="parsed_corpus.pkl"):
    """Parse every PDF under ``pdf_dir`` with LlamaParse, caching the result.

    Returns the list of parsed LlamaParse documents. If ``cache_file`` already
    exists it is loaded directly so that parsing (which costs API calls) only
    happens once.
    """
    from llama_parse import LlamaParse

    cache_path = Path(cache_file)
    if cache_path.exists():
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    input_files = sorted(str(p) for p in Path(pdf_dir).glob("*.pdf"))
    if not input_files:
        raise FileNotFoundError(
            f"No PDFs found in {pdf_dir!s}. The legacy paper corpus is provided on "
            "request (see papers/README.md)."
        )

    parser = LlamaParse(
        api_key=LLAMA_CLOUD_API_KEY,
        result_type="markdown",
        parsing_instruction=PARSING_INSTRUCTION,
    )
    documents = parser.load_data(input_files)
    with open(cache_path, "wb") as fh:
        pickle.dump(documents, fh)
    return documents


def build_query_engine(documents):
    """Build the re-ranked recursive query engine over the parsed corpus."""
    import nest_asyncio

    nest_asyncio.apply()
    require_openai_key()

    from llama_index.core import Settings, VectorStoreIndex
    from llama_index.core.node_parser import MarkdownElementNodeParser
    from llama_index.embeddings.openai import OpenAIEmbedding
    from llama_index.llms.openai import OpenAI
    from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker

    Settings.embed_model = OpenAIEmbedding(model=EMBED_MODEL)
    Settings.llm = OpenAI(model=LLM_MODEL)

    node_parser = MarkdownElementNodeParser(llm=Settings.llm, num_workers=8)
    nodes = node_parser.get_nodes_from_documents(documents, progress=False)
    base_nodes, objects = node_parser.get_nodes_and_objects(nodes)

    recursive_index = VectorStoreIndex(nodes=base_nodes + objects)
    reranker = FlagEmbeddingReranker(top_n=RERANK_TOP_N, model=RERANK_MODEL)
    return recursive_index.as_query_engine(
        similarity_top_k=RERANK_TOP_N,
        node_postprocessors=[reranker],
        verbose=True,
    )


def retrieve(query_engine, retrieval_prompt):
    """Return the 'retrieved information' summary for a knowledge-extraction prompt."""
    response = query_engine.query(retrieval_prompt)
    return response.response + "\n\n"


def confirm_relationships(retrieved_information, questions_prompt):
    """Ask the LLM to restate the extracted relationships (Fig. 4k)."""
    require_openai_key()
    client = openai.OpenAI()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Explains relationships between variables based on the "
                "provided retrieved information.",
            },
            {
                "role": "user",
                "content": f"Use the following retrieved information:\n"
                f"{retrieved_information}\n\n{questions_prompt}",
            },
        ],
        max_tokens=1500,
        temperature=random.uniform(0.7, 1.2),
    )
    return response.choices[0].message.content
