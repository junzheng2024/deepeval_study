from deepeval.classifiers import ToneAdherenceClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate


classifier = ToneAdherenceClassifier(tone="warm, plain-spoken, and under three sentences")
test_case = LLMTestCase(
    input="My package hasn't arrived.",
    actual_output="Sorry about that! I've checked and it's out for delivery today. I'll keep an eye on it for you.",
    expected_labels={classifier.name: "on_tone"},
)
evaluate(test_cases=[test_case], classifiers=[classifier])

