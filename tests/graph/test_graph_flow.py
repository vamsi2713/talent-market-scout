from langgraph.types import Command

from app.graph.builder import build_graph


def test_clear_request_skips_clarification():

    graph = build_graph()

    initial_state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bangalore",
            "seniority": "Mid-level",
            "currency": "INR",
        }
    }

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": "clear-request-001"
            }
        },
    )

    assert result["execution_status"] == "search_plan_ready"

    assert result["needs_clarification"] is False

    assert result["search_plan"]["location"] == "Bangalore"


def test_ambiguous_request_pauses_and_resumes():

    graph = build_graph()

    config = {
        "configurable": {
            "thread_id": "ambiguous-request-001"
        }
    }

    initial_state = {
        "request": {
            "role": "Engineer",
            "location": "Texas",
            "currency": "USD",
        }
    }

    paused_result = graph.invoke(
        initial_state,
        config=config,
    )

    assert "__interrupt__" in paused_result

    resumed_result = graph.invoke(
        Command(
            resume={
                "role": "Software Engineer"
            }
        ),
        config=config,
    )

    assert resumed_result["execution_status"] == "search_plan_ready"

    assert (
        resumed_result["request"]["role"]
        == "Software Engineer"
    )

    assert (
        resumed_result["search_plan"]["location"]
        == "Texas"
    )


def test_missing_location_requires_clarification():
    graph = build_graph()

    config = {
        "configurable": {
            "thread_id": "missing-location-test"
        }
    }

    result = graph.invoke(
        {
            "request": {
                "role": "Python Developer"
            }
        },
        config=config,
    )

    assert result["needs_clarification"] is True
    assert result["execution_status"] == "clarification_required"

    question_ids = [
        question["question_id"]
        for question in result["clarification_questions"]
    ]

    assert "location" in question_ids


def test_missing_role_requires_clarification():
    graph = build_graph()

    config = {
        "configurable": {
            "thread_id": "missing-role-test"
        }
    }

    result = graph.invoke(
        {
            "request": {
                "location": "Bengaluru"
            }
        },
        config=config,
    )

    assert result["needs_clarification"] is True
    assert result["execution_status"] == "clarification_required"

    question_ids = [
        question["question_id"]
        for question in result["clarification_questions"]
    ]

    assert "role" in question_ids
