from openai import OpenAI
import os
from dotenv import load_dotenv
from deepeval.dataset import EvaluationDataset, Golden
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import AnswerRelevancyMetric, GEval


load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are a helpful customer support chatbot.

You answer questions about our company.

Company information:
- Our company name is TechStore.
- We sell laptops, smartphones, and accessories.
- Our return policy allows returns within 30 days.
- Standard shipping takes 3-5 business days.
- Customer support is available Monday to Friday.
- Our support email is support@techstore.com.

If you don't know the answer, say that you don't know.
Do not invent information.
"""


def chatbot(user_message: str) -> str:

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content


dataset = EvaluationDataset(
    goldens=[

        Golden(
            input="What is the name of your company?",
            expected_output="Our company name is TechStore."
        ),

        Golden(
            input="What products do you sell?",
            expected_output=(
                "We sell laptops, smartphones, and accessories."
            )
        ),

        Golden(
            input="What is your return policy?",
            expected_output=(
                "You can return products within 30 days."
            )
        ),

        Golden(
            input="How long does shipping take?",
            expected_output=(
                "Standard shipping takes 3-5 business days."
            )
        ),

        Golden(
            input="When is customer support available?",
            expected_output=(
                "Customer support is available Monday to Friday."
            )
        ),

        Golden(
            input="What is your support email?",
            expected_output=(
                "Our support email is support@techstore.com."
            )
        ),

        Golden(
            input="Can I return a product after 60 days?",
            expected_output=(
                "No. Our return policy allows returns within 30 days."
            )
        ),

    ]
)


# Metric 1: Answer relevance
answer_relevancy = AnswerRelevancyMetric(
    threshold=0.5,
    model="gpt-4o-mini"
)


# Metric 2: Answer correctness
correctness = GEval(
    name="Answer Correctness",
    criteria=(
        "Evaluate whether the actual output correctly answers "
        "the user's input based on the expected output. "
        "The answer must contain the correct information. "
        "Do not penalize semantically equivalent answers "
        "just because their wording is different."
    ),
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    threshold=0.5,
    model="gpt-4o-mini"
)


# Execute every Golden in the dataset
@pytest.mark.parametrize(
    "golden",
    dataset.goldens
)
def test_chatbot(golden):

    # Step 1: Call the actual chatbot
    actual_response = chatbot(golden.input)

    # Step 2: Create DeepEval test case
    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_response,
        expected_output=golden.expected_output
    )

    # Step 3: Evaluate chatbot response
    assert_test(
        test_case=test_case,
        metrics=[
            answer_relevancy,
            correctness
        ]
    )