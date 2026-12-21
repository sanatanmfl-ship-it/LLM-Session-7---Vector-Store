
# STEP 1: Import existing vector_store object

from Vector_store_chroma_db import vector_store

# Step 2: Retrieving Stored Documents

stored_documents=vector_store.get()

print("*"*50)
print(f"Stored Documents length is:{len(stored_documents["ids"])}")
print("*"*50)
 
## Step 3: Query1

 
query_1=input("Enter the 1st question: ").strip()


## Step 4 : Query Search with Similarity score
print("*"*50)
print("\n The Search Similarity retriever for Query 1 is below")
print("*"*50)


similarity_retriever=vector_store.as_retriever(search_kwargs={"k":3})

result_1_similarity=similarity_retriever.invoke(query_1)

for i,documents in enumerate(result_1_similarity):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    print(f"The Page content is : {documents.page_content}")
        
    print("\n The Meta Data is  below")
    print(f"The Page content is : {documents.metadata}")
        
        
        
## Step 5: Query Search with MMR Score (MMR is Maximum Marginal Relevancy)
print("*"*50)
print("\n The MMR Search score for Query 1 is below")
print("*"*50)

mmr_retriever_1=vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":3,
        "fetch_k":10,
        "lambda_mult":0.5   
    }
)

## mmr is responsible for relevance and diversity,it is used
## for redundancy (repetition) reduction

result_2_mmr=mmr_retriever_1.invoke(query_1)


for i,documents in enumerate(result_2_mmr):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    print(f"The Page content is : {documents.page_content}")
        
    print("\n The Meta Data is  below")
    print(f"The Page content is : {documents.metadata}")


## Step 6: Query2

 
query_2=input("Enter the 2nd question: ").strip()


## Step 7: Query Search with MMR Score (MMR is Maximum Marginal Relevancy)
print("*"*50)
print("\n The MMR Search score for Query 2 is below")
print("*"*50)

mmr_retriever_2=vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":2,
        "fetch_k":5,
        "lambda_mult":0.5
    }
)

result_3_mmr=mmr_retriever_2.invoke(query_2)

for i,documents in enumerate(result_3_mmr):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    print(f"The Page content is : {documents.page_content}")
        
    print("\n The Meta Data is  below")
    print(f"The Page content is : {documents.metadata}")
