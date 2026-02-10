import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import yaml
from bs4 import BeautifulSoup

# MCP SDK imports
from mcp.server.fastmcp import FastMCP

try:
    from langchain_core.documents import Document
except Exception:
    from langchain.schema import Document

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_community.vectorstores import Chroma
except Exception:
    from langchain.vectorstores import Chroma

try:
    from langchain_openai import OpenAIEmbeddings
except Exception:
    OpenAIEmbeddings = None

try:
    from langchain_community.embeddings import FastEmbedEmbeddings
except Exception:
    FastEmbedEmbeddings = None


@dataclass
class AppConfig:
    url: Optional[str] = None
    query: Optional[str] = None
    persist_dir: str = "data/chroma"
    collection_name: str = "mcp_content"
    chunk_size: int = 900
    chunk_overlap: int = 90
    top_k: int = 3
    score_threshold: Optional[float] = None
    timeout: int = 10
    retries: int = 2
    user_agent: str = "RagMCP/1.0"
    embedding_provider: str = "fastembed"
    openai_embedding_model: str = "text-embedding-3-small"
    fastembed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    fastembed_cache_dir: Optional[str] = None
    output_path: Optional[str] = None
    ingest_only: bool = False


def load_config(path: Optional[str]) -> Dict[str, Any]:
    candidates: List[Path] = []
    if path:
        candidates.append(Path(path))
    else:
        cwd = Path.cwd()
        candidates.extend(
            [
                cwd / "config.yaml",
                cwd / "config.yml",
                cwd / "config.json",
            ]
        )
    for config_path in candidates:
        if not config_path.exists():
            continue
        with config_path.open("r", encoding="utf-8") as f:
            if config_path.suffix.lower() == ".json":
                data = json.load(f) or {}
            else:
                data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    return {}


def merge_config(base: AppConfig, overrides: Dict[str, Any]) -> AppConfig:
    merged = AppConfig(**base.__dict__)
    for key, value in overrides.items():
        if hasattr(merged, key) and value is not None:
            setattr(merged, key, value)
    return merged


def load_dotenv() -> None:
    dotenv_path = Path.cwd() / ".env"
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def env_overrides() -> Dict[str, Any]:
    mapping = {
        "MCP_URL": "url",
        "MCP_QUERY": "query",
        "MCP_PERSIST_DIR": "persist_dir",
        "MCP_COLLECTION": "collection_name",
        "MCP_CHUNK_SIZE": "chunk_size",
        "MCP_CHUNK_OVERLAP": "chunk_overlap",
        "MCP_TOP_K": "top_k",
        "MCP_SCORE_THRESHOLD": "score_threshold",
        "MCP_TIMEOUT": "timeout",
        "MCP_RETRIES": "retries",
        "MCP_USER_AGENT": "user_agent",
        "MCP_EMBEDDING_PROVIDER": "embedding_provider",
        "MCP_OPENAI_EMBEDDING_MODEL": "openai_embedding_model",
        "MCP_FASTEMBED_MODEL_NAME": "fastembed_model_name",
        "MCP_FASTEMBED_CACHE_DIR": "fastembed_cache_dir",
        "MCP_OUTPUT_PATH": "output_path",
    }
    overrides: Dict[str, Any] = {}
    for env_key, cfg_key in mapping.items():
        if env_key in os.environ:
            overrides[cfg_key] = os.environ[env_key]
    numeric_keys = {"chunk_size", "chunk_overlap", "top_k", "timeout", "retries"}
    for key in list(overrides.keys()):
        if key in numeric_keys:
            if not str(overrides[key]).strip():
                del overrides[key]
                continue
            overrides[key] = int(overrides[key])
    if "score_threshold" in overrides:
        if not str(overrides["score_threshold"]).strip():
            del overrides["score_threshold"]
        else:
            overrides["score_threshold"] = float(overrides["score_threshold"])
    return overrides


def fetch_html(url: str, timeout: int, retries: int, user_agent: str) -> str:
    session = requests.Session()
    headers = {"User-Agent": user_agent}
    last_error = None
    for _ in range(retries + 1):
        try:
            response = session.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.text
        except Exception as e:
            last_error = e
            time.sleep(1)
    raise RuntimeError(f"Failed to fetch url: {url}") from last_error


def extract_content(url: str, html: str) -> Tuple[Dict[str, Any], str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()
    title = None
    if soup.title and soup.title.get_text(strip=True):
        title = soup.title.get_text(strip=True)
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(strip=True) if h1 else None
    meta_description = None
    meta_tag = soup.find("meta", attrs={"name": "description"})
    if meta_tag and meta_tag.get("content"):
        meta_description = meta_tag.get("content")
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned_text = "\n".join(lines)
    metadata = {
        "source": url,
        "title": title,
        "description": meta_description,
        "fetched_at": int(time.time()),
    }
    return metadata, cleaned_text


def build_documents(url: str, html: str) -> List[Document]:
    metadata, content = extract_content(url, html)
    return [Document(page_content=content, metadata=metadata)]


def split_documents(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def build_embeddings(config: AppConfig):
    if config.embedding_provider == "openai":
        if OpenAIEmbeddings is None or "OPENAI_API_KEY" not in os.environ:
            if FastEmbedEmbeddings is None:
                raise RuntimeError("Embeddings not available. Install fastembed.")
            return FastEmbedEmbeddings(
                model_name=config.fastembed_model_name,
                cache_dir=config.fastembed_cache_dir,
            )
        return OpenAIEmbeddings(model=config.openai_embedding_model)
    if FastEmbedEmbeddings is None:
        raise RuntimeError("Embeddings not available. Install fastembed.")
    return FastEmbedEmbeddings(
        model_name=config.fastembed_model_name,
        cache_dir=config.fastembed_cache_dir,
    )


def build_vectorstore(config: AppConfig, embeddings, docs: List[Document]):
    persist_dir = Path(config.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma(
        collection_name=config.collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    if docs:
        vectorstore.add_documents(docs)
        if hasattr(vectorstore, "persist"):
            vectorstore.persist()
    return vectorstore


def retrieve(vectorstore, query: str, top_k: int, score_threshold: Optional[float]):
    if hasattr(vectorstore, "similarity_search_with_relevance_scores"):
        results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
        if score_threshold is not None:
            results = [r for r in results if r[1] >= score_threshold]
        return results
    docs = vectorstore.similarity_search(query, k=top_k)
    return [(doc, None) for doc in docs]


def save_output(payload: Dict[str, Any], output_path: Optional[str]):
    if not output_path:
        return
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url")
    parser.add_argument("--query")
    parser.add_argument("--config")
    parser.add_argument("--persist-dir")
    parser.add_argument("--collection-name")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--score-threshold", type=float)
    parser.add_argument("--embedding-provider")
    parser.add_argument("--fastembed-model-name")
    parser.add_argument("--fastembed-cache-dir")
    parser.add_argument("--output")
    parser.add_argument("--ingest-only", action="store_true")
    parser.add_argument("--mcp", action="store_true", help="Run as MCP Server")
    return parser.parse_args()


# MCP Server Implementation
mcp = FastMCP("RagMCP")

@mcp.tool()
async def ingest_url(url: str) -> str:
    """Ingest content from a URL into the vector database.
    
    Args:
        url: The URL to ingest content from.
    """
    config = AppConfig()
    load_dotenv()
    # Apply env overrides
    config = merge_config(config, env_overrides())
    
    try:
        html = fetch_html(url, config.timeout, config.retries, config.user_agent)
        documents = build_documents(url, html)
        
        chunked_docs = split_documents(documents, config.chunk_size, config.chunk_overlap)
        embeddings = build_embeddings(config)
        build_vectorstore(config, embeddings, chunked_docs)
        
        return f"Successfully ingested {len(chunked_docs)} chunks from {url}"
    except Exception as e:
        return f"Error ingesting {url}: {str(e)}"

@mcp.tool()
async def search(query: str) -> str:
    """Search the vector database and return retrieved content.
    
    Args:
        query: The user's question or search query.
    """
    config = AppConfig()
    load_dotenv()
    # Apply env overrides
    config = merge_config(config, env_overrides())
    
    embeddings = build_embeddings(config)
    # Re-initialize vectorstore for reading (empty docs list)
    vectorstore = build_vectorstore(config, embeddings, [])
    
    retrieved = retrieve(vectorstore, query, config.top_k, config.score_threshold)
    
    results = []
    for doc, score in retrieved:
        source = doc.metadata.get("source", "Unknown Source")
        title = doc.metadata.get("title", "No Title")
        score_str = f"{score:.4f}" if score is not None else "N/A"
        results.append(f"## Source: {title} ({source})\n**Score**: {score_str}\n\n{doc.page_content}\n")
        
    return "\n---\n".join(results) if results else "No relevant content found."


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    
    if args.mcp:
        mcp.run()
        return

    config = AppConfig()
    load_dotenv()
    config = merge_config(config, load_config(args.config))
    config = merge_config(config, env_overrides())
    config = merge_config(
        config,
        {
            "url": args.url,
            "query": args.query,
            "persist_dir": args.persist_dir,
            "collection_name": args.collection_name,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "top_k": args.top_k,
            "score_threshold": args.score_threshold,
            "embedding_provider": args.embedding_provider,
            "fastembed_model_name": args.fastembed_model_name,
            "fastembed_cache_dir": args.fastembed_cache_dir,
            "output_path": args.output,
            "ingest_only": args.ingest_only,
        },
    )
    if not config.url and not config.query:
        logging.error("请提供 --url 或 --query，或使用 --mcp 启动服务器")
        sys.exit(1)

    html = None
    documents: List[Document] = []
    extraction_metadata = None
    if config.url:
        try:
            html = fetch_html(config.url, config.timeout, config.retries, config.user_agent)
            documents = build_documents(config.url, html)
        except Exception:
            if html:
                fallback_dir = Path("artifacts")
                fallback_dir.mkdir(parents=True, exist_ok=True)
                fallback_path = fallback_dir / f"raw_html_{int(time.time())}.html"
                fallback_path.write_text(html, encoding="utf-8")
            raise
        extraction_metadata = documents[0].metadata if documents else None

    chunked_docs = split_documents(documents, config.chunk_size, config.chunk_overlap) if documents else []
    embeddings = build_embeddings(config)
    vectorstore = build_vectorstore(config, embeddings, chunked_docs)

    output: Dict[str, Any] = {
        "ingested": bool(chunked_docs),
        "chunks": len(chunked_docs),
        "metadata": extraction_metadata,
    }

    if config.ingest_only or not config.query:
        save_output(output, config.output_path)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    retrieved = retrieve(vectorstore, config.query, config.top_k, config.score_threshold)
    retrieved_payload = [
        {
            "content": doc.page_content,
            "metadata": doc.metadata,
            "score": score,
        }
        for doc, score in retrieved
    ]
    output["retrieved"] = retrieved_payload

    save_output(output, config.output_path)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
