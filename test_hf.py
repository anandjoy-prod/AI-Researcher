import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY", "")
HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
HF_ENDPOINT = "https://router.huggingface.co/v1"

print(f"Testing HF with model: {HF_MODEL}")
print(f"Endpoint: {HF_ENDPOINT}")

llm = ChatOpenAI(
    model=HF_MODEL,
    base_url=HF_ENDPOINT,
    api_key=HF_TOKEN,
)

try:
    response = llm.invoke("Hello, how are you?")
    print("Response successful!")
    print(response.content)
except Exception as e:
    print(f"Error: {e}")
