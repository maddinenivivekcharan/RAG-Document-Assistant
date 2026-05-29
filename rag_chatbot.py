import os
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from math import sqrt

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# Read PDF
reader = PdfReader("data/sample.pdf")

text = ""

for page in reader.pages:
    extracted = page.extract_text()

    if extracted:
        text += extracted

# Chunking
chunk_size = 300

chunks = []

for i in range(0, len(text), chunk_size):
    chunks.append(text[i:i+chunk_size])

# Create chunk embeddings
chunk_embeddings = []

for chunk in chunks:

    embedding = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunk
    )

    chunk_embeddings.append(
        embedding.embeddings[0].values
    )

# User question
question = input("Ask a question: ")

query_embedding = client.models.embed_content(
    model="gemini-embedding-001",
    contents=question
).embeddings[0].values

# Cosine similarity
def cosine_similarity(a, b):

    dot = sum(x*y for x, y in zip(a, b))

    norm_a = sqrt(sum(x*x for x in a))
    norm_b = sqrt(sum(x*x for x in b))

    return dot / (norm_a * norm_b)

# Retrieve top chunks
scores = []

for chunk, embedding in zip(chunks, chunk_embeddings):

    score = cosine_similarity(
        query_embedding,
        embedding
    )

    scores.append((score, chunk))

scores.sort(reverse=True)

top_chunks = scores[:3]

context = ""

for score, chunk in top_chunks:
    context += chunk + "\n\n"

# RAG Prompt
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

print("\nAnswer:")
print(response.text)
