from dotenv import load_dotenv
import os

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("Gemini API key missing!")

print("1. API key loaded successfully!")

print("2. Testing Gemini Embeddings...")

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vector = embeddings.embed_query(
    "What are the benefits of drinking water?"
)

print("Embedding successful! Dimensions:", len(vector))

print("3. Testing Gemini Chat...")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0
)

response = llm.invoke(
    "Reply exactly: Gemini connection successful"
)

print("Chat successful!")
print(response.content)

print("All tests completed!")