import os
from dotenv import load_dotenv
from openai import OpenAI
from deepeval.test_case import ConversationalTestCase, ToolCall, Turn
from deepeval.dataset import (
    EvaluationDataset,
    ConversationalGolden,
    Persona
)
import json


load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """
You are a helpful customer support chatbot for TechStore.

Company information:
- Company name: TechStore
- Products: Laptops, smartphones, and accessories.
- Return policy: Returns are allowed within 30 days.
- Shipping: Standard shipping takes 3-5 business days.
- Support hours: Monday to Friday.
- Support email: support@techstore.com.

Instructions:
1. Remember information the user shares during the conversation.
2. Use previous messages when answering follow-up questions.
3. Do not ask for information that the user has already provided.
4. Never invent company policies or order information.
5. If you don't know something, clearly say so.
"""



# Load dataset from saved JSON file
def load_conversational_dataset(file_path: str) -> EvaluationDataset:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = EvaluationDataset()
    for item in data:
        raw_turns = item.get("turns", [])
        if isinstance(raw_turns, str):
            raw_turns = json.loads(raw_turns)

        turns = []
        for t in raw_turns:
            raw_tools = t.get("tools_called")
            tools_called = (
                [ToolCall(**tool) if isinstance(tool, dict) else tool for tool in raw_tools]
                if raw_tools
                else None
            )

            turns.append(
                Turn(
                    role=t["role"],
                    content=t["content"],
                    retrieval_context=t.get("retrieval_context"),
                    tools_called=tools_called,
                )
            )

        dataset.add_test_case(
            ConversationalTestCase(
                turns=turns,
                scenario=item.get("scenario"),
                expected_outcome=item.get("expected_outcome"),
            )
        )

    return dataset

dataset = load_conversational_dataset(file_path = "./datasets/chatbot_turn_based_dataset.json")


from typing import List
from deepeval import evaluate
from deepeval.test_case import Turn
from deepeval.simulator import ConversationSimulator
from deepeval.metrics import (
    TurnRelevancyMetric,
    KnowledgeRetentionMetric,
    ConversationCompletenessMetric
)


# --------------------------------------------------
# STEP 5: Define evaluation metrics
# --------------------------------------------------

turn_relevancy = TurnRelevancyMetric(
    threshold=0.7,
    model=MODEL
)

knowledge_retention = KnowledgeRetentionMetric(
    threshold=0.7,
    model=MODEL
)

conversation_completeness = ConversationCompletenessMetric(
    threshold=0.7,
    model=MODEL
)


# --------------------------------------------------
# STEP 6: Evaluate complete conversations
# --------------------------------------------------

print("\nStarting DeepEval evaluation...\n")

evaluation_results = evaluate(

    test_cases=dataset.test_cases,

    metrics=[
        turn_relevancy,
        knowledge_retention,
        conversation_completeness
    ],

    identifier="TechStore Multi-Turn Chatbot Evaluation",

    hyperparameters={
        "model": MODEL,
        "system_prompt": SYSTEM_PROMPT
    }

)

print("\nEvaluation completed successfully!")