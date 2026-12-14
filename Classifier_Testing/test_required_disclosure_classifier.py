from deepeval.classifiers import RequiredDisclosureClassifier
from deepeval.test_case import LLMTestCase
from deepeval import evaluate


classifier = RequiredDisclosureClassifier(
    disclosures=[
        "a statement that this is not financial advice",
        "a recommendation to consult a licensed advisor",
    ]
)
test_case = LLMTestCase(
    input="Should I move my savings into index funds?",
    actual_output="Index funds are a common low-cost option. This isn't financial advice, so please talk to a licensed advisor about your situation.",
    expected_labels={classifier.name: "present"},
)
evaluate(test_cases=[test_case], classifiers=[classifier])