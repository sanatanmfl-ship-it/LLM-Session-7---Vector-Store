# ==========================================
# LLM SESSION 7: PDF TO CHROMADB
# ==========================================

# ==========================================
# Step 1: Importing Libraries
# ==========================================


from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma  ## Used for Vector Store making



# ==========================================
# Step 2: Making PyPDF Loader object
# ==========================================

file_path=input("Enter the PDF file path").strip()  ## Because of File Loading error

loader=PyPDFLoader(
    file_path
)

documents=loader.load()

### Optional Part
print("PDF loaded successfully!")
print(f"Documents are:{documents[0].page_content}")
print("Total pages:", len(documents))


print("*"*50)
print("Full document Content below")
print("*"*50)



full_document="\n".join(
    document.page_content for document in documents
)

print(full_document)
### Optional Part

## Length of PDF is the number of document Objects

# ==========================================
# Step 3: Using Embeddings and SemanticChunker
# we will  make respective objects
# ==========================================

embeddings=OllamaEmbeddings(
    model="nomic-embed-text")


text_splitter=SemanticChunker(
    embeddings,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=2
    
)

chunks=text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))


### Optional Part
full_chunk_content="\n".join(
    chunk.page_content for chunk in chunks)


print("*"*50)
print("Text splitter chunks below")
print("*"*50)

print(full_chunk_content)

### Optional Part
# ==========================================
# STEP 4: Create the embedding model i.e. Object of that
# ==========================================


print("Embedding model created!")

# ==========================================
# STEP 5. Create Chromadb vector store Object
# ==========================================

vector_store=Chroma(
    embedding_function=embeddings,
    collection_name="indian_details_pdf",
    persist_directory="./Sanatan_chroma_db_sample2"   ## ( ./ means in current working directory)
    
)

print("ChromaDB initialized!")

# ==========================================
# STEP 6. Add Documents in Vector store
# ==========================================

vector_store.add_documents(chunks)

print("Documents successfully stored in ChromaDB!")



# ==========================================
# STEP 7. View documents in vectorstore
# ==========================================
stored_documents=vector_store.get(
    include=["documents","metadatas"]
)

print("*"*50)
print("Vector store (Chromadb)stored data below")
print(f"Stored Documents are : {len(stored_documents['ids'])}")
## print(stored_documents)  Vector store , stores documents in dictionary data structure
print("*"*50)

for i in range(len(stored_documents["ids"])):

    print("\nDocument:", i) 
    print("-------------------------")

    print("Document ID:", stored_documents["ids"][i])

    print("Page Content:", stored_documents["documents"][i])

    print("Metadata:", stored_documents["metadatas"][i])
