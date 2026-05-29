import os
import numpy as np
import faiss

from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

# Load API key
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# --------------------------
# STEP 1: Read PDF
# --------------------------

reader = PdfReader("data/sample.pdf")

text = ""

for page in reader.pages:
    extracted = page.extract_text()

    if extracted:
        text += extracted

# --------------------------
# STEP 2: Chunking
# --------------------------

chunk_size = 300

chunks = []

for i in range(0, len(text), chunk_size):
    chunks.append(text[i:i + chunk_size])

print("Chunks created:", len(chunks))

# --------------------------
# STEP 3: Create Embeddings
# --------------------------

embedding_list = []

for chunk in chunks:

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunk
    )

    vector = result.embeddings[0].values

    embedding_list.append(vector)

print("Embeddings created!")

# --------------------------
# STEP 4: Convert to NumPy
# --------------------------

embeddings_np = np.array(
    embedding_list,
    dtype="float32"
)

dimension = embeddings_np.shape[1]

# --------------------------
# STEP 5: Create FAISS Index
# --------------------------

index = faiss.IndexFlatL2(dimension)

index.add(embeddings_np)

print("FAISS index created!")

# --------------------------
# STEP 6: User Question
# --------------------------

question = input("\nAsk a question: ")

query_embedding = client.models.embed_content(
    model="gemini-embedding-001",
    contents=question
).embeddings[0].values

query_np = np.array(
    [query_embedding],
    dtype="float32"
)

# --------------------------
# STEP 7: Search FAISS
# --------------------------

k = 3

distances, indices = index.search(
    query_np,
    k
)

# --------------------------
# STEP 8: Build Context
# --------------------------

context = ""

for idx in indices[0]:
    context += chunks[idx]
    context += "\n\n"

# --------------------------
# STEP 9: RAG Prompt
# --------------------------

prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}
"""

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)

# --------------------------
# STEP 10: Final Answer
# --------------------------

print("\nAnswer:\n")
print(response.text)