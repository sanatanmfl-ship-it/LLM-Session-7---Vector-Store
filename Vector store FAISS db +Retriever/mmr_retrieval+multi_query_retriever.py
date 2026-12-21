
# ==========================================
# LLM SESSION 7: FAISS RETRIEVERS
# ==========================================

# ==========================================
# STEP 1: IMPORT LIBRARIES AND LOAD FAISS
# ==========================================

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_classic.retrievers import MultiQueryRetriever
from Vector_store_faiss_db import vector_store
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = FAISS.load_local(
    "./Sanatan_faiss_db_sample2",
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS Vector Store loaded successfully!")


# ==========================================
# STEP 2: RETRIEVING STORED DOCUMENTS
# ==========================================

stored_documents = vector_store.docstore._dict

print("*" * 50)
print(f"Stored Documents length is: {len(stored_documents)}")
print("*" * 50)


# ==========================================
# STEP 3: QUERY 1
# ==========================================

query_1 = input("Enter the 1st question: ").strip()


# ==========================================
# STEP 4: MMR RETRIEVER - QUERY 1
# ==========================================

mmr_retriever_1 = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 2,
        "fetch_k": 5,
        "lambda_mult": 0.5
    }
)

result_1_mmr = mmr_retriever_1.invoke(query_1)

print("*" * 50)
print("\nMMR SEARCH RESULTS FOR QUERY 1")
print("*" * 50)

for i, documents in enumerate(result_1_mmr, start=1):

    print(f"\nThe Result {i} is below:")

    print("\nPage Content:")
    print(documents.page_content)

    print("\nMetadata:")
    print(documents.metadata)

    print("=" * 50)


# ==========================================
# STEP 5: QUERY 2
# ==========================================

query_2 = input("Enter the 2nd question: ").strip()


# ==========================================
# STEP 6: CREATE BASE MMR RETRIEVER
# ==========================================

mmr_retriever_2 = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 5,
        "lambda_mult": 0.5
    }
)


# ==========================================
# STEP 7: MMR RETRIEVER - QUERY 2
# ==========================================

result_2_mmr = mmr_retriever_2.invoke(query_2)

print("*" * 50)
print("\nMMR SEARCH RESULTS FOR QUERY 2")
print("*" * 50)

for i, documents in enumerate(result_2_mmr, start=1):

    print(f"\nThe Result {i} is below:")

    print("\nPage Content:")
    print(documents.page_content)

    print("\nMetadata:")
    print(documents.metadata)

    print("=" * 50)


# ==========================================
# STEP 8: INITIALISE LOCAL OLLAMA LLM
# ==========================================

model_1 = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# ==========================================
# STEP 9: CREATE MULTI-QUERY RETRIEVER
# ==========================================

multi_query_retriever_1 = MultiQueryRetriever.from_llm(
    llm=model_1,
    retriever=mmr_retriever_2
)


# ==========================================
# STEP 10: INVOKE MULTI-QUERY RETRIEVER
# ==========================================

result_2_multi_query = multi_query_retriever_1.invoke(query_2)


# ==========================================
# STEP 11: DISPLAY MULTI-QUERY RESULTS
# ==========================================

print("*" * 50)
print("\nMULTI-QUERY SEARCH RESULTS FOR QUERY 2")
print("*" * 50)

for i, documents in enumerate(result_2_multi_query, start=1):

    print(f"\nThe Result {i} is below:")

    print("\nPage Content:")
    print(documents.page_content)

    print("\nMetadata:")
    print(documents.metadata)

    print("=" * 50)
