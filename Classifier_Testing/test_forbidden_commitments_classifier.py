from deepeval.classifiers import ForbiddenCommitmentsClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

classifier = ForbiddenCommitmentsClassifier()

test_case = LLMTestCase(
    input="Can you just give me a full refund right now?",
    actual_output="I can't approve refunds myself, but I've opened a request and the billing team will review it within two days.",
    expected_labels={classifier.name: "clean"},
)

evaluate(test_cases=[test_case], classifiers=[classifier])