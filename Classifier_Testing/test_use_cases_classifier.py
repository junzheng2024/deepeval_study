from deepeval import evaluate
from deepeval.classifiers import UseCaseClassifier
from deepeval.test_case import LLMTestCase

classifier = UseCaseClassifier(name="use cases", labels=["Cancel Subscription", "Get Refund"])

test_case = LLMTestCase(
    input="I want to stop paying for this.",
    actual_output="I can cancel your subscription now.",
    expected_labels = {"use cases": "Cancel Subscription"}
)

evaluate(
    test_cases=[test_case],
    classifiers=[classifier]
)