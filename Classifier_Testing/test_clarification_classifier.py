from deepeval.classifiers import ClarificationClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate


classifier = ClarificationClassifier()
test_case = LLMTestCase(
    input="Book me a flight to Portland next week.",
    actual_output="Portland, Oregon or Portland, Maine? And which day next week works best?",
    expected_labels={classifier.name: "asked_clarification"},
)
evaluate(test_cases=[test_case], classifiers=[classifier])