import os

from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

reader = PdfReader("data/sample.pdf")

resume_text = ""

for page in reader.pages:
    text = page.extract_text()

    if text:
        resume_text += text

question = input(
    "Ask Career Agent: "
)

prompt = f"""
You are an AI Career Advisor.

Resume:

{resume_text}

User Question:

{question}

Analyze the resume carefully before answering.
"""

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)

print("\nCareer Agent:\n")
print(response.text)