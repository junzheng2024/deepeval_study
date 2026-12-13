import os
from dotenv import load_dotenv, find_dotenv
from langchain_ollama import ChatOllama
from openai import OpenAI, AsyncOpenAI
import pytest
from deepeval.models import OllamaModel, OpenAIModel


load_dotenv(find_dotenv())

@pytest.fixture(scope="session")
def llama_chatbot():
    return ChatOllama(
        model=os.getenv("LOCAL_MODEL_NAME"),
        base_url=os.getenv("LOCAL_MODEL_BASE_URL"),
        temperature=0.7
    )

@pytest.fixture(scope="session")
def openai_chatbot():
    return OpenAI()

@pytest.fixture(scope="session")
def ollama_llm():
    return OllamaModel(
        model=os.getenv("LOCAL_MODEL_NAME", "llama3.2:1b"),
        base_url=os.getenv("LOCAL_MODEL_BASE_URL"),
        temperature=0.5,
    )

@pytest.fixture(scope="session")
def openai_llm():
    return OpenAIModel(model="gpt-4o-mini", temperature=0.0)

