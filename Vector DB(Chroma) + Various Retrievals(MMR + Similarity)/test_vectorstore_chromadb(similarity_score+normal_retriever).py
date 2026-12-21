
# ==========================================
# LLM SESSION 7: TEST VECTOR STORE
# ==========================================


# STEP 1: Import existing vector_store object

from Vector_store_chroma_db import vector_store

# Step 2: Retrieving Stored Documents

stored_documents=vector_store.get()

## Temporary Commenting Stored Documents section , for preventing longer Output

## Viewing the length and contents of stored documents
"""
print("*"*50)
print(f"Stored Documents length is:{len(stored_documents["ids"])}")
print("*"*50)

print("\n Stored Documents contents below")

for i in range(len(stored_documents)):  
    print(f"The Page number is : {i+1}")
    
    print("\nThe id is below:")
    print(f"The Id of the page number is:{stored_documents["ids"][i]}")
    
    print("\nThe Page_content is below:")
    print(f"The Id of the page number is:{stored_documents["documents"][i]}")
    
    print("\nThe Meta Data is below:")
    print(f"The Id of the page number is:{stored_documents["metadatas"][i]}")
    
    
print("*"*50)
""" 
## Step 3: Query1
    
query_1=input("Enter the question: ").strip()


## Step 4 : Query Search with Similarity score
print("*"*50)
print("\n The Search Similarity score for Query 1 is below")
print("*"*50)

result_1=vector_store.similarity_search_with_score(query_1,k=2)  
## It Returns Tuple  ,which we have to Unpack

for i,(documents,score) in enumerate(result_1):
    
    print(f"Match {i+1} is below")
    
    print("\n The Page_content is below: ")
    
    print(f"The Page content is : {documents.page_content}")
    
    print("\n The Meta Data is below: ")
        
    print(f"The Meta Data is : {documents.metadata}")
    
    print("\n The Document score is below: ")
            
    print(f"The Document score is : {score}")
    
## Step 5: Making VectorStore Retriever Object

similarity_retriever=vector_store.as_retriever(search_kwargs={"k":3})


## Step 6 :Invoking The Retriever (The Retriever will return list of documents Objects)

result_1_similarity_retriever=similarity_retriever.invoke(query_1)


print("*"*50)
print("\n The Retriever 1 Results with similarity are below:")

for i,documents in enumerate(result_1_similarity_retriever):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    print(f"The Page content is : {documents.page_content}")
        
    print("\n The Meta Data is  below")
    print(f"The Page content is : {documents.metadata}")
        
    
## Step 7: Query 2

query_2=input("Enter the second question: ").strip()


## Step 8 Query Search with Similarity score
print("*"*50)
print("\n The Search Similarity score for Query 2 is below")
print("*"*50)


result_2=vector_store.similarity_search_with_score(query_2,k=3)
    

## It Returns Tuple  ,which we have to Unpack
for i,(documents,score) in enumerate(result_2):
    
    print(f"Match {i+1} is below")
        
    print("\n The Page_content is below: ")
        
    
    print(f"The Page Section is: {documents.page_content}")
    
    print("\n The Meta Data is below: ")

    
    print(f"The Page Section is: {documents.metadata}")
    
    print("\n The Document score is below: ")

    
    print(f"The Document score is: {score}")

## Step 9 Making The Retriever Object now (Returns List objects )

similarity_retriever_2=vector_store.as_retriever(search_kwargs={"k":3})

result_2_similarity_retriever=similarity_retriever_2.invoke(query_2)

print("*"*50)
print("\n The Retriever 2 Results with similarity are below:")

for i,documents in enumerate(result_2_similarity_retriever):
    
    print(f"The Result {i+1} is below:")
    
    print("\n The Page Contents are below")
    
    print(f"The Page Content is : {documents.page_content}")
    
    print("\n The Meta Data is  below")

    print(f"The Page Content is : {documents.metadata}")