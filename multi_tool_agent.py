import os
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

# Read Resume
reader = PdfReader("data/sample.pdf")

resume_text = ""

for page in reader.pages:
    text = page.extract_text()

    if text:
        resume_text += text


def resume_analyzer(question):

    prompt = f"""
    You are a Resume Reviewer.

    Resume:
    {resume_text}

    Question:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


def project_recommender(question):

    prompt = f"""
    You are an AI Project Mentor.

    Resume:
    {resume_text}

    Recommend projects based on the student's profile.

    Question:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


def interview_coach(question):

    prompt = f"""
    You are a Technical Interviewer.

    Resume:
    {resume_text}

    Ask interview questions and evaluate readiness.

    Question:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


question = input("Ask Agent: ")

if "project" in question.lower():

    result = project_recommender(question)

elif "interview" in question.lower():

    result = interview_coach(question)

else:

    result = resume_analyzer(question)

print("\nAgent Response:\n")
print(result)