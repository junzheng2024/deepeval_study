import os
from dotenv import load_dotenv
from openai import OpenAI
from deepeval.evaluate import DisplayConfig
from deepeval.test_case import Turn
from deepeval.dataset import (
    EvaluationDataset,
    ConversationalGolden,
    Persona
)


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


def chatbot(user_input: str, conversation_history: list) -> str:

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Include previous conversation messages
    for turn in conversation_history:

        messages.append({
            "role": turn.role,
            "content": turn.content
        })

    # Add current user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0
    )

    return response.choices[0].message.content or ""

# Load dataset from saved JSON file
dataset = EvaluationDataset()

dataset.add_goldens_from_json_file(
    file_path="./datasets/chatbot_scenario_based_dataset.json"
)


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
# STEP 1: Create model callback
# --------------------------------------------------

def model_callback(
    input: str,
    turns: List[Turn]
) -> Turn:

    """
    This function connects DeepEval's simulator
    to our actual chatbot.
    """

    # Call the actual chatbot with conversation history
    response = chatbot(
        user_input=input,
        conversation_history=turns
    )

    # Return assistant response as a DeepEval Turn
    return Turn(
        role="assistant",
        content=response
    )


# --------------------------------------------------
# STEP 2: Initialize Conversation Simulator
# --------------------------------------------------

simulator = ConversationSimulator(
    model_callback=model_callback
)


# --------------------------------------------------
# STEP 3: Generate conversations
# --------------------------------------------------

print("\nStarting conversation simulation...\n")

conversational_test_cases = simulator.simulate(

    conversational_goldens=dataset.goldens,

    # Maximum number of simulated user messages
    max_user_simulations=6
)


print("\nConversation simulation completed!")

print(
    f"Generated conversations: "
    f"{len(conversational_test_cases)}"
)


# --------------------------------------------------
# STEP 4: Display generated conversations
# --------------------------------------------------

for index, test_case in enumerate(
    conversational_test_cases,
    start=1
):

    print("\n" + "=" * 60)

    print(f"CONVERSATION {index}")

    print("=" * 60)

    for turn in test_case.turns:

        print(f"\n{turn.role.upper()}:")
        print(turn.content)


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

    test_cases=conversational_test_cases,

    metrics=[
        turn_relevancy,
        knowledge_retention,
        conversation_completeness
    ],

    identifier="TechStore Multi-Turn Chatbot Evaluation",

    hyperparameters={
        "model": MODEL,
        "system_prompt": SYSTEM_PROMPT
    },
    #save the result for this hyperparameters
    display_config = DisplayConfig(
        results_folder="./evals"
    )

)

print("\nEvaluation completed successfully!")