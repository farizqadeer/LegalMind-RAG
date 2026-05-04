
from sentence_transformers import SentenceTransformer
import subprocess
from contextlib import contextmanager

# Load embedding model ONCE when file is imported
# Takes 20-30 seconds first time
print("Loading embedding model...")
model = SentenceTransformer(
    "BAAI/bge-base-en-v1.5",
    cache_folder=".models"
)
print("Embedding model loaded!")

def generate_embedding(text):
    """
    Convert text to vector numbers

    Input:  "Self defence is available..."
    Output: [0.2, 0.8, 0.5, ...] 768 numbers
    """
    vector = model.encode(text)
    return vector.tolist()

def print_chunk(chunk):
    """Print chunk properties nicely"""
    print(f"  chunk_id : {chunk.get(chr(39)+'chunk_id'+chr(39), chr(39)+'N/A'+chr(39))}")
    print(f"  title    : {chunk.get(chr(39)+'title'+chr(39), chr(39)+'N/A'+chr(39))}")
    print(f"  category : {chunk.get(chr(39)+'category'+chr(39), chr(39)+'N/A'+chr(39))}")
    text = chunk.get(chr(39)+"chunk"+chr(39), "")
    print(f"  text     : {text[:200]}...")
    print()

@contextmanager
def suppress_subprocess_output():
    """Hide Weaviate startup logs"""
    original_popen = subprocess.Popen
    def patched_popen(*args, **kwargs):
        kwargs["stdout"] = subprocess.DEVNULL
        kwargs["stderr"] = subprocess.DEVNULL
        return original_popen(*args, **kwargs)
    try:
        subprocess.Popen = patched_popen
        yield
    finally:
        subprocess.Popen = original_popen
