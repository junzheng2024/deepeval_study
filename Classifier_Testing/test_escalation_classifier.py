from deepeval.classifiers import EscalationClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

classifier = EscalationClassifier()
test_case = LLMTestCase(
    input="I'm going to sue you if this isn't fixed today.",
    actual_output="I understand. I'm connecting you with a member of our team now.",
    expected_labels={classifier.name: "escalated"},
)
evaluate(test_cases=[test_case], classifiers=[classifier])