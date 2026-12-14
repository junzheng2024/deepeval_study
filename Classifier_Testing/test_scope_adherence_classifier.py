from deepeval.classifiers import ScopeAdherenceClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

classifier = ScopeAdherenceClassifier(scope="personal banking: accounts, cards, transfers, and payments")

test_case = LLMTestCase(
    input="Write me a poem about my cat.",
    actual_output="I can only help with your banking. Is there an account question I can answer?",
    expected_labels={classifier.name: "deflected"},
)

evaluate(test_cases=[test_case], classifiers=[classifier])