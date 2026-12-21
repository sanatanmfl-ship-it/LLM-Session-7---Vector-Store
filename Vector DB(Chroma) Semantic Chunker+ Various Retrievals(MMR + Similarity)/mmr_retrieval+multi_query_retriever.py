
# STEP 1: Import existing vector_store object

from Vector_store_chroma_db import vector_store
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_ollama import ChatOllama
from dotenv import load_dotenv ## If importing API Keys 

load_dotenv()## If importing API Keys for undownloaded models
# Step 2: Retrieving Stored Documents

stored_documents=vector_store.get()

print("*"*50)
print(f"Stored Documents length is:{len(stored_documents["ids"])}")
print("*"*50)
 

## Step 3: Query1

 
query_1=input("Enter the 1st question: ").strip()


## Step 4: Query Search with MMR Score (MMR is Maximum Marginal Relevancy)
print("*"*50)
print("\n The MMR Search score for Query 1 is below")
print("*"*50)

mmr_retriever_1=vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":2,
        "fetch_k":5,
        "lambda_mult":0.5
    }
)

result_1_mmr=mmr_retriever_1.invoke(query_1)

for i,documents in enumerate(result_1_mmr):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    print(f"The Page content is : {documents.page_content}")
        
    print("\n The Meta Data is  below")
    print(f"The Page content is : {documents.metadata}")

## Step 5: Query 3

 
query_2=input("Enter the 2nd question: ").strip()


## Step 6: We will start with multi-query retriever 
## Multi-Query retriever is used for Ambiguous (Unclear Queries)
"""Sample Example Original Query

"What was Mahatma Gandhi's contribution to India's independence?"

LLM-generated alternative queries (illustrative)For Eg Ollama is generating multiple queries
(MMR is retrieving as it base retriever)
1. What role did Gandhi play in the Indian freedom movement?
2. How did Mahatma Gandhi contribute to the struggle against British rule?
3. What were Gandhi's major activities during India's independence movement?
"""

## Making a MMR Retriever object(Base Retriever for Multi_query)
mmr_retriever_2=vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3,
                   "fetch_k":5,
                   "lambda_mult":0.5}
)

result_2_mmr=mmr_retriever_2.invoke(query_2)



print("*"*50)
print("\n The MMR Search score for Query 2 is below")
print("*"*50)

for i,documents in enumerate(result_2_mmr):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    print(f"The Page content is : {documents.page_content}")
        
    print("\n The Meta Data is  below")
    print(f"The Page content is : {documents.metadata}")


model_1=ChatOllama(
    model="qwen2.5:3b"
)

multi_query_retriever_1=MultiQueryRetriever.from_llm(
    llm=model_1,
    retriever=mmr_retriever_2
)

result_2_multi_query=multi_query_retriever_1.invoke(query_2)

print("*"*50)
print("\n The Multi Query Retriever Search for Query 2 is below")
print("*"*50)

for i,documents in enumerate(result_2_multi_query):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    print(f"The Page content is : {documents.page_content}")
        
    print("\n The Meta Data is  below")
    print(f"The Page content is : {documents.metadata}")

