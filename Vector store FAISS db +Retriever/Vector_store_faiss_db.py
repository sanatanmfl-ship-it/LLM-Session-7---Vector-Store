# ==========================================
# LLM SESSION 7: PDF TO CHROMADB
# ==========================================

# ==========================================
# Step 1: Importing Libraries
# ==========================================


from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.vectorstores import FAISS  ## Used for Vector Store making Faiss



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
# STEP 5. Create FAISS DB vector store Object
# ==========================================
## ( ./ means in current working directory)
vector_store=FAISS.from_documents(documents=chunks,
                   embedding=embeddings
                   )

print("FAISS initialized!")

# ==========================================
# STEP 6. SAVE Vector store FAISS Local
# ==========================================

vector_store.save_local("./Sanatan_faiss_db_sample2")

print("Documents successfully stored in FAISS!")




# ==========================================
# STEP 7. View documents in vectorstore
# ==========================================
stored_documents=vector_store.docstore._dict



print("*"*50)
print("FAISS Vector Store stored data below")
print(f"FAISS Stored Documents length is : {len(stored_documents)}")
## print(stored_documents)  Vector store , stores documents in dictionary data structure
print("*"*50)

for i,(document_id,document) in enumerate(stored_documents.items()):

    print("\nDocument:", i+1) 
    print("-------------------------")

    print("Document ID:",document_id )

    print("Page Content:",document.page_content)

    print("Metadata:", document.metadata)
