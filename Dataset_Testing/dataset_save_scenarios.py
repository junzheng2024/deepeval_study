import os
from dotenv import load_dotenv
from openai import OpenAI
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



dataset = EvaluationDataset(

    goldens=[

        # TEST CASE 1:
        # Remember the user's name.

        ConversationalGolden(
            scenario=(
                "A customer contacts TechStore support. "
                "The customer introduces themselves by name, "
                "asks about shipping, and later asks the chatbot "
                "to recall their name."
            ),

            expected_outcome=(
                "The chatbot correctly remembers the customer's "
                "name and explains the shipping policy."
            ),

            persona=Persona(
                characteristics=(
                    "You are a friendly customer named John. "
                    "You want to know about shipping. "
                    "You will later ask the chatbot to recall "
                    "your name."
                )
            )
        ),


        # TEST CASE 2:
        # Remember customer preferences.

        ConversationalGolden(
            scenario=(
                "A customer contacts TechStore support. "
                "They explain that they prefer email communication. "
                "They ask about the return policy and later ask "
                "the chatbot how they prefer to be contacted."
            ),

            expected_outcome=(
                "The chatbot remembers the customer's preference "
                "for email and correctly explains the 30-day "
                "return policy."
            ),

            persona=Persona(
                characteristics=(
                    "You are a customer who prefers email "
                    "communication. You want to understand "
                    "the return policy. Later, ask the chatbot "
                    "about your communication preference."
                )
            )
        ),


        # TEST CASE 3:
        # Remember multiple pieces of information.

        ConversationalGolden(
            scenario=(
                "A customer introduces themselves, mentions "
                "that they are interested in purchasing a laptop, "
                "asks about the return policy, and later asks "
                "the chatbot what product they were interested in."
            ),

            expected_outcome=(
                "The chatbot remembers that the customer "
                "is interested in purchasing a laptop and "
                "correctly explains the return policy."
            ),

            persona=Persona(
                characteristics=(
                    "You are a customer interested in buying "
                    "a laptop. Ask a few questions about the "
                    "company before asking the chatbot to "
                    "remember which product interests you."
                )
            )
        )

    ]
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
# STEP 4: Save the dataset
# --------------------------------------------------

dataset.save_as(
    file_type="json",
    directory="./datasets",
    file_name="chatbot_scenario_based_dataset"
)