from deepeval.classifiers import InstructionCompletenessClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

classifier = InstructionCompletenessClassifier()

test_case = LLMTestCase(
    input="Summarize the meeting notes, list the action items, and suggest a date for the follow-up.",
    actual_output="Summary: ... Action items: 1. ... 2. ... Suggested follow-up: next Tuesday.",
    expected_labels={classifier.name: "complete"},
)

evaluate(test_cases=[test_case], classifiers=[classifier])
