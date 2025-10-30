# Example with LangChain (Character-based)


# Import the required tools from LangChain
# CharacterTextSplitter → helps break large text into smaller chunks
# Document → represents each chunk as a structured document with metadata
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document

def create_dummy_document():
    """Creates a sample text document for testing."""
    return (
        "Artificial Intelligence (AI) is transforming industries across the world.\n\n"
        "From healthcare and finance to education and logistics, AI-powered systems "
        "are enabling better decisions, faster predictions, and smarter automation.\n\n"
        "LangChain is an open-source framework that simplifies building LLM-based "
        "applications by connecting language models with external data and tools.\n\n"
        "Chunking long documents helps manage large texts efficiently for embedding "
        "and vector search, especially in retrieval-augmented generation (RAG) setups."
    )

def perform_fixed_size_chunking(document, chunk_size=1000, chunk_overlap=200):
    """
    This function splits a long text document into smaller, fixed-size pieces (chunks)
    with a specified amount of overlap between each piece.

    Example: If chunk_size=1000 and chunk_overlap=200,
    then each new chunk starts 800 characters after the previous one ends,
    giving you some overlap for better context retention.

    Parameters:
        document (str): The text you want to break up.
        chunk_size (int): How big each chunk should be (default 1000 characters).
        chunk_overlap (int): How many characters should overlap between chunks (default 200).

    Returns:
        list: A list of 'Document' objects, each representing one chunk
              along with helpful metadata.
    """

    # Step 1: Create a text splitter with the desired settings.
    # The separator "\n\n" means it will try to split on double newlines first.
    text_splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    
    # Step 2: Use the splitter to actually divide the input text into chunks.
    chunks = text_splitter.split_text(document)
    print(f"Document split into {len(chunks)} chunks")  # Just to confirm how many chunks we got.
    
    # Step 3: Convert each chunk into a Document object (so we can store metadata about it).
    documents = []
    for i, chunk in enumerate(chunks):
        doc = Document(
            page_content=chunk,  # The actual text of the chunk
            metadata={           # Useful info about the chunk
                "chunk_id": i,                        # The chunk's index (starting from 0)
                "total_chunks": len(chunks),          # Total number of chunks created
                "chunk_size": len(chunk),             # Actual character length of this chunk
                "chunk_type": "fixed-size"            # Label to indicate the chunking strategy
            }
        )
        documents.append(doc)
    
    # Step 4: Return the final list of chunked Document objects.
    return documents


# Example usage — this block runs only if the script is executed directly
if __name__ == "__main__":
    
    # Here, 'create_dummy_document()' should generate or load a sample text.
    # (You’ll need to define this function elsewhere.)
    document = create_dummy_document()
    
    # Perform the fixed-size chunking using the function above.
    chunked_docs = perform_fixed_size_chunking(
        document,
        chunk_size=1000,   # Each chunk will be roughly 1000 characters long
        chunk_overlap=200  # Each chunk will overlap the previous one by 200 characters
    )
    
    # Print summary of how many chunks we created.
    print("\n----- CHUNKING RESULTS -----")
    print(f"Total chunks: {len(chunked_docs)}")
    
    # Display one sample chunk (the middle one)
    print("\n----- EXAMPLE CHUNK -----")
    middle_chunk_idx = len(chunked_docs) // 2
    example_chunk = chunked_docs[middle_chunk_idx]
    print(f"Chunk {middle_chunk_idx} content ({len(example_chunk.page_content)} characters):")
    print("-" * 40)
    print(example_chunk.page_content)  # Show the actual text
    print("-" * 40)
    print(f"Metadata: {example_chunk.metadata}")  # Show its metadata
    
    # Helpful guidance for next steps if using Databricks Vector Search
    print("\nThese documents are ready for embedding and storage in Databricks Vector Search")
    print("Example next steps:")
    print("1. Create embeddings using the Databricks embedding endpoint")
    print("2. Store documents and embeddings in a Delta table")
    print("3. Create a Vector Search index for retrieval")
