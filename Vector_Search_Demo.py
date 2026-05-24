# Databricks notebook source
# MAGIC %md
# MAGIC # Building Embeddings & Vector Search
# MAGIC
# MAGIC In the previous notebook we:
# MAGIC - Parsed PDFs
# MAGIC - Cleaned text
# MAGIC - Created chunks
# MAGIC
# MAGIC Now we will:
# MAGIC - Generate embeddings
# MAGIC - Build a vector index
# MAGIC - Perform retrieval
# MAGIC - Improve results using reranking

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install Dependencies

# COMMAND ----------

# MAGIC %pip install databricks-vectorsearch mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Chunked Data

# COMMAND ----------

chunk_df = spark.table("main.default.demo_chunks")

display(chunk_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Add Unique IDs
# MAGIC
# MAGIC Vector indexes require a primary key.

# COMMAND ----------

from pyspark.sql.functions import monotonically_increasing_id

chunk_df = chunk_df.withColumn("id", monotonically_increasing_id())

display(chunk_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Delta Table

# COMMAND ----------

chunk_df.write.format("delta").mode("overwrite").saveAsTable("main.default.demo_chunks_vs")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Enable Change Data Feed

# COMMAND ----------

spark.sql("""
ALTER TABLE main.default.demo_chunks_vs
SET TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Sample Embedding

# COMMAND ----------

import mlflow.deployments

deploy_client = mlflow.deployments.get_deploy_client("databricks")

question = "How is AI transforming healthcare?"

response = deploy_client.predict(
    endpoint="databricks-gte-large-en",
    inputs={"input": [question]}
)

embedding = response.data[0]["embedding"]

print("Embedding: ", embedding)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Vector Search Client

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Vector Search Index

# COMMAND ----------

VECTOR_SEARCH_ENDPOINT = "demo_endpoint"

index_name = "main.default.demo_healthcare_index"

vsc.create_delta_sync_index_and_wait(
    endpoint_name=VECTOR_SEARCH_ENDPOINT,
    index_name=index_name,
    source_table_name="main.default.demo_chunks_vs",
    primary_key="id",
    embedding_source_column="chunk",
    embedding_model_endpoint_name="databricks-gte-large-en",
    pipeline_type="TRIGGERED"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Index

# COMMAND ----------

index = vsc.get_index(index_name="main.default.demo_healthcare_index")

print(index.describe())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Semantic Search

# COMMAND ----------

query_text = "How does AI improve diagnosis?"

results = index.similarity_search(
    query_text=query_text,
    columns=["path", "chunk"],
    num_results=3
)

display(results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hybrid Search

# COMMAND ----------

results_hybrid = index.similarity_search(
    query_text="predictive analytics in hospitals",
    columns=["path", "chunk"],
    query_type="hybrid",
    num_results=5
)

display(results_hybrid)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Filter by Document

# COMMAND ----------

filtered_results = index.similarity_search(
    query_text="AI system architecture",
    columns=["path", "chunk"],
    filters={"chunk LIKE": "%deployment%"},
    num_results=5
)

display(filtered_results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Re-ranking Results

# COMMAND ----------

from databricks.vector_search.reranker import DatabricksReranker

reranked_results = index.similarity_search(
    query_text="What are healthcare AI challenges?",
    columns=["path", "chunk"],
    num_results=5,
    reranker=DatabricksReranker(columns_to_rerank=["chunk"])
)

display(reranked_results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Best Practices
# MAGIC
# MAGIC - Use clean chunks
# MAGIC - Keep chunk sizes balanced
# MAGIC - Use metadata filters
# MAGIC - Retrieve only relevant chunks
# MAGIC - Use reranking when precision matters

# COMMAND ----------

# MAGIC %md
# MAGIC ## Final Summary
# MAGIC
# MAGIC We built a full retrieval pipeline:
# MAGIC
# MAGIC PDF → Parsing → Chunking → Embeddings → Vector Search → Retrieval
# MAGIC
# MAGIC This is the core architecture behind modern RAG systems.