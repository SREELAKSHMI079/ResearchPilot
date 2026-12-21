
from app.agents.graph import route_after_agent


def test_agent_routes_to_end_when_answer_exists():
    state = {
        "final_answer": "Research completed.",
        "agent_rounds": 1
    }

    assert route_after_agent(state) == "end"


def test_agent_routes_to_synthesis_after_max_rounds():
    state = {
        "final_answer": "",
        "agent_rounds": 4
    }

    assert route_after_agent(state) == "synthesize"


def test_agent_routes_to_tools_when_more_rounds_allowed():
    state = {
        "final_answer": "",
        "agent_rounds": 1
    }

    assert route_after_agent(state) == "tools"
