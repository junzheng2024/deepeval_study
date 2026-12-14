from deepeval import evaluate
from deepeval.classifiers import TopicClassifier
from deepeval.test_case import LLMTestCase

classifier = TopicClassifier(name="topics", labels=["Pricing", "Billing", "Onboarding"])

test_case = LLMTestCase(
    input="How much is the Pro plan?",
    actual_output="The Pro plan is $20 a month.",
    expected_labels = {"topics": "Pricing"}
)

evaluate(
    test_cases=[test_case],
    classifiers=[classifier]
)