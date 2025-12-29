from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
import streamlit as st

load_dotenv()

@st.cache_resource
def get_embeddings():
    """Cache the embeddings model - expensive to initialize"""
    return OpenAIEmbeddings(model="text-embedding-3-small")

@st.cache_resource(show_spinner="Building vector store...")
def build_vector_store(text: str):
    """
    Build and cache vector store from text.
    Streamlit will automatically cache based on the text content hash.
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")
    
    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    # Use create_documents for better compatibility
    docs = splitter.create_documents([text])
    chunks = [doc.page_content for doc in docs]
    return FAISS.from_texts(chunks, embeddings)

def retrieve_rules(store, query, k=8):
    docs = store.similarity_search(query, k=k)
    return "\n\n".join(f"[Chunk {i+1}]\n{d.page_content}" for i, d in enumerate(docs))

def retrieve_rules_for_cards(store, cards, category, k_per_card=6):
    """Retrieve rules for each card separately and combine"""
    all_docs = []
    seen_content = set()
    
    # Try retrieving for each card individually
    for card in cards:
        queries = [
            f"{card} {category} rewards",
            f"{card} {category} cashback",
            f"{card} rewards program",
            category
        ]
        for query in queries:
            docs = store.similarity_search(query, k=k_per_card)
            for doc in docs:
                # Avoid duplicates
                if doc.page_content not in seen_content:
                    seen_content.add(doc.page_content)
                    all_docs.append(doc)
    
    # If we have results, return them, otherwise do a general search
    if all_docs:
        return "\n\n".join(f"[Chunk {i+1}]\n{d.page_content}" for i, d in enumerate(all_docs[:20]))
    else:
        # Fallback to general search
        docs = store.similarity_search(f"{category} rewards", k=k_per_card * 2)
        return "\n\n".join(f"[Chunk {i+1}]\n{d.page_content}" for i, d in enumerate(docs))
