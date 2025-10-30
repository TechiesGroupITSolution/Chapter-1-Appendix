# Import necessary tools from LangChain and Python
# RecursiveCharacterTextSplitter → intelligently splits long code or text
#   based on language-aware syntax (e.g., class, function, line breaks)
# Language → provides prebuilt configurations for specific programming languages
# Document → wraps each chunk with metadata for later use
# re → used to detect functions, classes, and imports using regex
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_core.documents import Document
import re


def perform_code_chunking(code_document, language="python", chunk_size=100, chunk_overlap=15):
    """
    Performs code chunking using LangChain's language-aware RecursiveCharacterTextSplitter.

    This method splits a code document into smaller, meaningful pieces 
    such as functions, classes, and imports — instead of arbitrary cuts.
    The chunking respects code structure for better retrieval and understanding.

    Args:
        code_document (str): The source code to be chunked
        language (str): The programming language (default: Python)
        chunk_size (int): Target number of characters per chunk
        chunk_overlap (int): Number of overlapping characters between consecutive chunks

    Returns:
        list: A list of LangChain 'Document' objects representing code chunks with metadata
    """

    # Step 1: Select the language-aware text splitter based on user input.
    # This ensures code is chunked respecting its syntax (e.g., 'def', 'class', '{}', etc.)
    if language.lower() == "python":
        code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    elif language.lower() == "javascript":
        code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.JS,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    elif language.lower() == "java":
        code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.JAVA,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    elif language.lower() == "go":
        code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.GO,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    elif language.lower() == "rust":
        code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.RUST,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    else:
        # Fallback option: if language is not recognized, use generic separators.
        # It still tries to preserve function and class boundaries where possible.
        code_splitter = RecursiveCharacterTextSplitter(
            separators=["\nclass ", "\ndef ", "\n\n", "\n", " ", ""],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len
        )
        
    # Step 2: Split the input code into chunks using the chosen splitter
    code_chunks = code_splitter.split_text(code_document)
    print(f"Code document split into {len(code_chunks)} chunks")
    
    # Step 3: Identify the type of code inside each chunk (function, class, import, etc.)
    documents = []
    for i, chunk in enumerate(code_chunks):

        # Detect whether the chunk contains a function, class, or import statement
        function_match = re.search(r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', chunk)
        class_match = re.search(r'class\s+([a-zA-Z_][a-zA-Z0-9_]*)', chunk)
        import_match = re.search(r'import\s+([a-zA-Z_][a-zA-Z0-9_\.]*)', chunk)
        
        # Default type for unidentified chunks
        chunk_type = "code_segment"

        # Assign a structure name and type based on what was found
        if function_match:
            chunk_type = "function"
            structure_name = function_match.group(1)
        elif class_match:
            chunk_type = "class"
            structure_name = class_match.group(1)
        elif import_match:
            chunk_type = "import"
            structure_name = import_match.group(1)
        else:
            structure_name = f"segment_{i}"  # fallback name if no match found
        
        # Step 4: Wrap each code chunk into a LangChain Document with metadata
        # Metadata helps in identifying and filtering chunks later (e.g., during vector search)
        doc = Document(
            page_content=chunk,  # The actual piece of code
            metadata={
                "chunk_id": i,                             # Sequential ID for the chunk
                "total_chunks": len(code_chunks),          # Total number of chunks created
                "language": language,                      # Programming language
                "chunk_type": chunk_type,                  # function, class, import, etc.
                "structure_name": structure_name,          # Name of the function/class
                "lines": chunk.count('\n') + 1             # Line count in this chunk
            }
        )
        documents.append(doc)
    
    # Step 5: Return all processed code chunks
    return documents


# ---------------------------------------------------------
# Helper function to create a sample Python code document
# ---------------------------------------------------------
def create_python_document():
    """
    Creates a small, realistic Python code sample to demonstrate code chunking.
    This mimics a data science or ML workflow (imports, functions, and classes).
    """
    python_code = """
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load and prepare data
def load_data(filepath):
    \"\"\"Load data from CSV file\"\"\"
    df = pd.read_csv(filepath)
    print(f"Loaded data with {df.shape[0]} rows and {df.shape[1]} columns")
    return df

def preprocess_data(df, target_column):
    \"\"\"Preprocess the data for training\"\"\"
    df = df.fillna(df.mean())  # Fill missing values
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    return X, y

class ModelTrainer:
    \"\"\"Class to handle model training and evaluation\"\"\"
    def __init__(self, model_type='rf', random_state=42):
        if model_type == 'rf':
            self.model = RandomForestClassifier(random_state=random_state)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def train(self, X, y, test_size=0.2):
        \"\"\"Train the model with train-test split\"\"\"
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        self.model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, self.model.predict(X_train))
        test_acc = accuracy_score(y_test, self.model.predict(X_test))
        print(f"Training accuracy: {train_acc:.4f}")
        print(f"Testing accuracy: {test_acc:.4f}")
        return self.model

    def get_feature_importance(self, feature_names):
        \"\"\"Get feature importance from the model\"\"\"
        importances = self.model.feature_importances_
        for name, score in zip(feature_names, importances):
            print(f"{name}: {score:.4f}")

if __name__ == "__main__":
    df = load_data("data.csv")
    X, y = preprocess_data(df, target_column="target")
    trainer = ModelTrainer()
    trainer.train(X, y)
    trainer.get_feature_importance(X.columns)
"""
    return python_code


# ---------------------------------------------------------
# Example usage for Databricks and demonstration
# ---------------------------------------------------------
if __name__ == "__main__":
    # Step 1: Create a test Python document
    python_document = create_python_document()
    
    # Step 2: Perform code chunking using the defined function
    chunked_docs = perform_code_chunking(
        python_document,
        language="python",
        chunk_size=100,   # Smaller chunk size for demonstration
        chunk_overlap=15  # Small overlap for context continuity
    )
    
    # Step 3: Display summary of results
    print("\n----- CHUNKING RESULTS -----")
    print(f"Total code chunks: {len(chunked_docs)}")
    
    # Step 4: Summarize how many chunks belong to each type (function/class/etc.)
    chunk_types = {}
    for doc in chunked_docs:
        chunk_type = doc.metadata["chunk_type"]
        chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1
    
    print("\n----- CODE STRUCTURE BREAKDOWN -----")
    for chunk_type, count in chunk_types.items():
        print(f"{chunk_type}: {count} chunks")
    
    # Step 5: Display one sample function chunk for clarity
    print("\n----- EXAMPLE FUNCTION CHUNK -----")
    function_chunks = [doc for doc in chunked_docs if doc.metadata["chunk_type"] == "function"]
    if function_chunks:
        example_chunk = function_chunks[0]
        print(f"Function: {example_chunk.metadata['structure_name']}")
        print("-" * 40)
        print(example_chunk.page_content)
        print("-" * 40)
    
    # Step 6: Databricks Vector Search integration hints
    print("\nTo use with Databricks:")
    print("1. Store code chunks in a Delta table with metadata.")
    print("2. Generate embeddings using:")
    print("   from langchain_community.embeddings import DatabricksEmbeddings")
    print("   embeddings = DatabricksEmbeddings(endpoint='databricks-bge-large-en')")
    print("3. Create a Vector Search index for semantic code retrieval.")
    print("4. Use function/class metadata for filtering during code queries.")
