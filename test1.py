# Example with LangChain (Recursive approach)
# Import necessary tools from LangChain and Python standard libraries
# RecursiveCharacterTextSplitter → smart text splitter that tries to break text
#   at logical, semantic boundaries (like paragraphs, sentences, words, etc.)
# Document → used to wrap chunks with metadata
# re → regular expressions for pattern matching (used to detect section titles)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import re


def create_dummy_document():
    """Creates a longer sample document for testing semantic chunking."""
    return (
        "# Introduction\n"
        "Artificial Intelligence (AI) is transforming industries worldwide. "
        "From healthcare and finance to education, AI helps automate decisions.\n\n"
        "# Applications\n"
        "AI in healthcare improves diagnostics and treatment. "
        "In finance, it enhances fraud detection and algorithmic trading.\n\n"
        "# Challenges\n"
        "Despite progress, AI faces issues like data bias, explainability, and ethics.\n\n"
        "# Conclusion\n"
        "Semantic chunking helps break text meaningfully, preserving logical sections "
        "for vector search and LLM applications."
    )


def perform_semantic_chunking(document, chunk_size=500, chunk_overlap=100):
    """
    This function performs **semantic chunking** — it splits a document into
    meaningful text chunks, trying to keep related sentences together.

    Instead of cutting strictly by size, it splits at logical places such as:
    - Paragraphs
    - Sentences
    - Words
    This helps preserve context within each chunk.

    Args:
        document (str): The raw text document to split
        chunk_size (int): The target size (in characters) for each chunk
        chunk_overlap (int): How much content overlaps between consecutive chunks

    Returns:
        list: A list of LangChain 'Document' objects with metadata for each chunk
    """

    # Step 1: Create the text splitter with semantic (logical) separators
    # The order of separators defines the fallback splitting priority.
    # It tries "\n\n" (paragraph), then "\n" (line), then ". " (sentence), etc.
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    
    # Step 2: Perform the splitting process
    # This returns smaller, semantically meaningful text pieces
    semantic_chunks = text_splitter.split_text(document)
    print(f"Document split into {len(semantic_chunks)} semantic chunks")
    
    # Step 3: Define regular expressions to detect section titles
    # These patterns help tag chunks with section names (for metadata)
    section_patterns = [
        r'^#+\s+(.+)$',      # Markdown-style headers, e.g., "## Introduction"
        r'^.+\n[=\-]{2,}$',  # Underlined headers (e.g., "Title\n=====")
        r'^[A-Z\s]+:$'       # ALL CAPS section titles ending with colon, e.g., "ABSTRACT:"
    ]
    
    # Step 4: Convert each text chunk into a Document object with metadata
    documents = []
    current_section = "Introduction"  # Default section name
    
    for i, chunk in enumerate(semantic_chunks):
        # Step 4.1: Try to detect section title inside this chunk
        chunk_lines = chunk.split('\n')
        for line in chunk_lines:
            for pattern in section_patterns:
                match = re.match(pattern, line, re.MULTILINE)
                if match:
                    # If a pattern matches, update current section name
                    current_section = match.group(0)
                    break
        
        # Step 4.2: Calculate semantic density
        # This measures how "meaningful" the chunk is (non-stopwords vs total words)
        words = re.findall(r'\b\w+\b', chunk.lower())  # Extract all words
        stopwords = ['the', 'and', 'is', 'of', 'to', 'a', 'in', 'that', 'it', 'with', 'as', 'for']
        content_words = [w for w in words if w not in stopwords]
        semantic_density = len(content_words) / max(1, len(words))
        
        # Step 4.3: Create a Document object for each chunk
        doc = Document(
            page_content=chunk,
            metadata={
                "chunk_id": i,                             # Index of this chunk
                "total_chunks": len(semantic_chunks),      # Total number of chunks created
                "chunk_size": len(chunk),                  # Actual character length
                "chunk_type": "semantic",                  # Chunking method
                "section": current_section,                # Detected section name
                "semantic_density": round(semantic_density, 2)  # Value between 0 and 1
            }
        )
        documents.append(doc)
    
    # Step 5: Return the processed list of semantically enriched chunks
    return documents


# Example usage block for running directly (standalone script)
if __name__ == "__main__":

    # Step 1: Create or load a sample text document
    # (Assumes 'create_dummy_document()' exists and returns a text string)
    document = create_dummy_document()
    
    # Step 2: Perform semantic chunking with chosen parameters
    chunked_docs = perform_semantic_chunking(
        document,
        chunk_size=500,   # Target 500-character chunks
        chunk_overlap=100 # Overlap of 100 characters between chunks
    )
    
    # Step 3: Display summary results
    print("\n----- CHUNKING RESULTS -----")
    print(f"Total semantic chunks: {len(chunked_docs)}")
    
    # Step 4: Print an example chunk from the middle
    print("\n----- EXAMPLE SEMANTIC CHUNK -----")
    middle_chunk_idx = len(chunked_docs) // 2
    example_chunk = chunked_docs[middle_chunk_idx]
    print(f"Chunk {middle_chunk_idx} content ({len(example_chunk.page_content)} characters):")
    print("-" * 40)
    print(example_chunk.page_content)  # Print the actual text of the chunk
    print("-" * 40)
    print(f"Metadata: {example_chunk.metadata}")  # Print its metadata
    
    # Step 5: Analyze how chunks are distributed across sections
    section_counts = {}
    for doc in chunked_docs:
        section = doc.metadata["section"]
        section_counts[section] = section_counts.get(section, 0) + 1
    
    print("\n----- SECTION DISTRIBUTION -----")
    for section, count in section_counts.items():
        print(f"{section}: {count} chunks")
    
    # Step 6: Guidance for integration with Databricks
    print("\nTo integrate with Databricks:")
    print("1. Create embeddings using the Databricks embedding API:")
    print("   from langchain_community.embeddings import DatabricksEmbeddings")
    print("   embeddings = DatabricksEmbeddings(endpoint='databricks-bge-large-en')")
    print("2. Store documents and embeddings in a Delta table")
    print("3. Create a Vector Search index using the semantic metadata for filtering")
