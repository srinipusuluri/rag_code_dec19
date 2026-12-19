# =====================================================================
# COMPLETE CUSTOMER SUPPORT BUSINESS HOURS RAG PIPELINE
# =====================================================================
# This script implements a complete Retrieval-Augmented Generation (RAG)
# system using Hugging Face embeddings, a local Chroma vector database,
# and a local Hugging Face LLM (GPT-2) via LangChain.
# =====================================================================

# ---------------------------------------------------------------------
# 1. IMPORTS & SETUP
# ---------------------------------------------------------------------
# We import LangChain components for structuring documents, computing embeddings,
# managing our vector database, and creating local LLM pipeline wrappers.
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------
# 2. DEFINING THE KNOWLEDGE BASE (THE "RESOURCES")
# ---------------------------------------------------------------------
# This list contains the raw unstructured knowledge base text about customer support hours.
business_hours_data = [
    "The general customer support hotline is open Monday through Friday from 8:00 AM to 6:00 PM EST. It is closed on weekends.",
    "Technical support chat assistance is available 24/7, including holidays and weekends.",
    "The billing and account inquiry department is open Monday through Friday from 9:00 AM to 5:00 PM EST and closed on weekends.",
    "The enterprise priority support desk is available 24 hours a day, 7 days a week, for SLA contract holders.",
    "Holiday hours: All non-essential customer service lines are closed on New Year's Day, Thanksgiving Day, and Christmas Day."
]

# Wrap the raw strings into LangChain Document objects so they can carry metadata and be indexed
documents = [Document(page_content=text) for text in business_hours_data]
print(f"[Setup] Loaded {len(documents)} documents into memory.")

# ---------------------------------------------------------------------
# 3. CREATING VECTOR EMBEDDINGS & INDEXING
# ---------------------------------------------------------------------
# Initialize a Hugging Face sentence transformer model to convert texts into numerical vectors (embeddings)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create a local, in-memory Chroma vector database populated with our documents and their embeddings
vector_store = Chroma.from_documents(documents, embeddings)

# Set up the retriever to fetch the top 2 documents most semantically similar to any user query
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
print("[Setup] Embedded documents and initialized retriever.")

# ---------------------------------------------------------------------
# 4. INITIALIZING THE GENERATIVE LLM
# ---------------------------------------------------------------------
# We use 'gpt2' as a lightweight, open-source model that can run locally without API keys
model_id = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

# Define the Hugging Face text generation pipeline
hf_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100,
    pad_token_id=tokenizer.eos_token_id
)

# Wrap the Hugging Face pipeline in LangChain's LLM interface
llm = HuggingFacePipeline(pipeline=hf_pipeline)
print(f"[Setup] Generative model '{model_id}' successfully loaded.\n")

# ---------------------------------------------------------------------
# 5. THE RAG EXECUTION PIPELINE
# ---------------------------------------------------------------------
def rag_query(question):
    """
    Core RAG function executing: 
    1. Retrieval: Fetch relevant source documents from the vector database.
    2. Augmentation: Format the context and question into a structured prompt.
    3. Generation: Pass the prompt to the LLM to get the final answer.
    """
    # --- Step 1: Retrieval ---
    print("[1/3] Retrieving relevant documents...")
    retrieved_docs = retriever.invoke(question)
    for idx, doc in enumerate(retrieved_docs):
         print(f"  -> Retrieved Document {idx + 1}: {doc.page_content}")
    context = "\n".join([doc.page_content for doc in retrieved_docs])

    # --- Step 2: Augmentation ---
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    print("\n[2/3] Formatted prompt sent to the LLM:")
    print("-" * 60)
    print(prompt)
    print("-" * 60)

    # --- Step 3: Generation ---
    print("\n[3/3] Generating response from the LLM...")
    response = llm.invoke(prompt)
    return response

# ---------------------------------------------------------------------
# 6. RUNNING AN EXAMPLE USER QUERY
# ---------------------------------------------------------------------
user_query = "When can I reach the billing department?"
print(f"Query: {user_query}\n")

# Execute RAG workflow
answer = rag_query(user_query)

print("\n===================== FINAL OUTPUT =====================")
print(answer)
print("========================================================")
