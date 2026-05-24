# Databricks notebook source
# MAGIC %md
# MAGIC # Embeddings & Vector Search for RAG
# MAGIC
# MAGIC In the previous notebook, we parsed PDFs and created clean chunks.
# MAGIC
# MAGIC Now we move to the next RAG stage:
# MAGIC
# MAGIC **Chunks → Embeddings → Vector Search → Retrieval**
# MAGIC
# MAGIC Good retrieval is the foundation of every successful RAG system.

# COMMAND ----------

# MAGIC %md
# MAGIC ## What are Embeddings?
# MAGIC
# MAGIC Embeddings are numerical representations of text stored in specialized **vector databases**
# MAGIC
# MAGIC They convert language into vectors (lists of numbers) so machines can compare meaning mathematically.
# MAGIC
# MAGIC Similar meanings → vectors are close together.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Why Embeddings Matter in RAG
# MAGIC
# MAGIC RAG systems search embeddings instead of raw text.
# MAGIC
# MAGIC Pipeline:
# MAGIC - Convert chunks into embeddings
# MAGIC - Store vectors in a vector database
# MAGIC - Compare user queries against vectors
# MAGIC - Retrieve the most relevant chunks

# COMMAND ----------

# MAGIC %md
# MAGIC ## Embedding Models
# MAGIC
# MAGIC Embedding models generate vectors from text. It is a specialized machine learning model (typically a deep neural network) designed to convert high-dimensional unstructured data—such as text, images, or audio—into lower-dimensional numerical vectors. **Think of it as a translator that converts human-readable content into machine-readable lists of floating-point numbers, ensuring that inputs with similar meanings produce vectors that are mathematically close to each other.**
# MAGIC
# MAGIC Key factors:
# MAGIC - Domain specialization. Domain-specific models often deliver superior results for specialized content.
# MAGIC - Context window size. Text exceeding this limit gets truncated or ignored, making effective chunking strategies essential for long documents.
# MAGIC - Embedding dimensions. Higher dimensions (larger arrays) capture more nuance and improve semantic detail but increase cost.
# MAGIC
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ![](/Workspace/Users/apostolos1927@gmail.com/Building Retrieval Agent/embeddings.png)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Embedding Alignment
# MAGIC
# MAGIC Documents and user queries should use the SAME embedding model. If the model trained primarily on long-form documents but your application uses short, informal queries, the vector representations may not align well
# MAGIC
# MAGIC This keeps both in the same vector space and improves retrieval accuracy.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Vector Databases
# MAGIC
# MAGIC Vector databases store embeddings efficiently.
# MAGIC
# MAGIC Unlike SQL databases:
# MAGIC - SQL → exact matching
# MAGIC - Vector DB → semantic similarity
# MAGIC
# MAGIC In Databricks we use Mosaic AI Vector Search.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Search Types
# MAGIC
# MAGIC ### Similarity Search
# MAGIC Finds semantically similar chunks. Retrieves content based on semantic correlation.
# MAGIC
# MAGIC ### Full-Text Search
# MAGIC Finds exact keyword matches.
# MAGIC
# MAGIC ### Hybrid Search
# MAGIC Combines semantic + keyword search.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Similarity Metrics
# MAGIC
# MAGIC Common vector comparison methods:
# MAGIC
# MAGIC - Euclidean distance
# MAGIC - Manhattan distance
# MAGIC - Cosine similarity. Measures the cosine of the angle between two vectors. A higher score means greater similarity. This is the most popular metric for text embeddings because it focuses on semantic meaning

# COMMAND ----------

# MAGIC %md
# MAGIC ## K-Nearest Neighbors (KNN) vs Approximate Nearest Neighbors (ANN)
# MAGIC
# MAGIC ### KNN
# MAGIC - Exact search. An exact search method that calculates the distance between the query vector and every vector in the database.
# MAGIC - Very accurate
# MAGIC - Slow at scale
# MAGIC
# MAGIC ### ANN
# MAGIC - Approximate search. A strategy that trades a small amount of accuracy for dramatic speed gains
# MAGIC - Extremely fast
# MAGIC - Standard in production RAG systems

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reranking
# MAGIC
# MAGIC Similarity search can retrieve weak matches.Similarity does not equal semantic relevance. A document might be mathematically close to your query in vector space yet remain irrelevant contextually
# MAGIC
# MAGIC Reranking improves precision:
# MAGIC
# MAGIC 1. Retrieve top chunks
# MAGIC 2. Re-score results
# MAGIC 3. Keep most relevant chunks
# MAGIC
# MAGIC Better context = fewer hallucinations.

# COMMAND ----------

# MAGIC %md
# MAGIC ![](/Workspace/Users/apostolos1927@gmail.com/Building Retrieval Agent/reranker.png)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Mosaic AI Vector Search
# MAGIC
# MAGIC Databricks provides:
# MAGIC - Managed vector database
# MAGIC - Delta Lake integration
# MAGIC - Automatic synchronization
# MAGIC - Unity Catalog governance

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ingestion Modes
# MAGIC
# MAGIC ### Managed Embeddings
# MAGIC Databricks computes embeddings automatically.
# MAGIC
# MAGIC ### Self-Managed Embeddings
# MAGIC You compute vectors yourself.
# MAGIC
# MAGIC ### Direct CRUD
# MAGIC Insert vectors directly through APIs.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Best Practices
# MAGIC
# MAGIC - Use high-quality chunks
# MAGIC - Keep chunk sizes balanced
# MAGIC - Use metadata filtering
# MAGIC - Use reranking for important queries
# MAGIC - Balance latency vs accuracy

# COMMAND ----------

# MAGIC %md
# MAGIC ## Final Summary
# MAGIC
# MAGIC Embeddings power semantic retrieval in RAG systems.
# MAGIC
# MAGIC Combining:
# MAGIC - Good chunking
# MAGIC - Strong embeddings
# MAGIC - Vector search
# MAGIC - Reranking
# MAGIC
# MAGIC creates reliable production-grade retrieval systems.