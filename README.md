```markdown
# Simple RAG Model for Customer Support Business Hours

This repository contains a simple, self-contained implementation of a **Retrieval-Augmented Generation (RAG)** pipeline designed to answer queries regarding a company's customer support business hours.

It is optimized as an educational tool for students to learn how to combine vector search and local generative models using **LangChain** and **Hugging Face**.

## 🚀 Project Overview

Traditional LLMs might hallucinate details or fail to answer questions about specific, private company datasets. This project demonstrates how RAG solves this problem by:
1. **Retrieval**: Querying an in-memory vector database (`Chroma`) to find the actual operating hours of the department requested.
2. **Augmentation**: Injecting those hours (context) directly into a structured prompt alongside the user's question.
3. **Generation**: Allowing a local LLM (`GPT-2`) to synthesize an accurate answer based solely on the retrieved facts.

## 🛠️ Tech Stack & Libraries
- **Orchestration**: [LangChain](https://github.com/langchain-ai/langchain) (Core, Community, and Hugging Face integrations)
- **Embeddings Model**: `sentence-transformers/all-MiniLM-L6-v2` via Hugging Face
- **Vector Database**: [ChromaDB](https://github.com/chroma-core/chroma) (Local, in-memory instance)
- **Generative Language Model**: `gpt2` (Local transformer pipeline running on CPU/GPU)

## 📋 Installation

Before running the code, install the required dependencies:

```bash
pip install langchain-community langchain-huggingface sentence-transformers langchain chromadb transformers
```

## 💻 How It Works

- **Knowledge Base**: Contains explicit guidelines for the general hotline, technical support (24/7), billing department, priority support, and holiday rules.
- **Diagnostic Output**: The script includes pipeline markers (`[1/3]`, `[2/3]`, `[3/3]`) that print precisely what documents were retrieved and what exact prompt text was sent to the LLM behind the scenes.

## 🧑‍🏫 Educational Takeaways for Students
- Observe how unstructured text is embedded and indexed into dense mathematical vector spaces.
- Understand how semantic similarity search identifies relevant information even with varying phrasing.
- Examine prompt engineering dynamically by looking at the formatted prompt printout.
```
