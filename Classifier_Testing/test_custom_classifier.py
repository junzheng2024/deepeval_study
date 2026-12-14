from deepeval import evaluate
from deepeval.classifiers import Classifier, Label
from deepeval.test_case import LLMTestCase

topic_classifier = Classifier(
    name="customer_support_topic",
    labels=[
        Label(
            name="billing",
            description="Questions about payments and invoices."
        ),
        Label(
            name="refund",
            description="Requests to get money back."
        ),
        Label(
            name="shipping",
            description="Questions about product delivery."
        )
    ]
)

test_case = LLMTestCase(
    input="I purchased a product last week. Can I get my money back?",
    actual_output="I can help you request a refund.",
    expected_labels={
        "customer_support_topic": "refund"
    }
)

evaluate(test_cases = [test_case], classifiers = [topic_classifier])