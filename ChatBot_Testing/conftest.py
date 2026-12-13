import pytest
from deepeval.test_case import ConversationalTestCase, Turn

test_cases = [
        ConversationalTestCase(
        turns=[
                Turn(role="user", content="Hi!"),
                Turn(role="assistant", content="Hello! How can I help you today?"),
            ]
        ),
        ConversationalTestCase(
            turns=[
                Turn(role="user", content="Cancel my order."),
                Turn(role="assistant", content="I can help with that. What is your order number?"),
            ]
        ),  
    ]

@pytest.fixture(params=test_cases, ids=["greeting", "cancel_order"])
def conversation_test_case(request) -> ConversationalTestCase:
    return request.param