from vlm.blip_vlm import VLMAnalyzer
from agent.context_manager import ContextManager
from agent.alert_agent import AlertAgent
from agent.query_filter_agent import QueryFilterAgent


def test_end_to_end_drone_security_pipeline():
    """
    High-level system test:
    - VLM generates captions
    - Context manager stores memory
    - Alert agent produces a valid decision
    - Query filter enforces semantic constraints (non-hardcoded)
    """

    # VLM 
    vlm = VLMAnalyzer()
    caption = vlm.analyze("sample_images/1.jpg")

    assert isinstance(caption, str)
    assert len(caption.strip()) > 0

    # Context Manager
    memory = ContextManager()
    memory.update(
        caption="a blue truck parked at the main gate",
        time="12:00",
        location="Main Gate"
    )
    memory.update(
        caption="a man standing at the main gate at night",
        time="00:01",
        location="Main Gate"
    )

    context_text = memory.get_context_text()
    assert "Main Gate" in context_text
    assert "12:00" in context_text

    #  Alert Agent 
    alert_agent = AlertAgent()
    alert_output = alert_agent.evaluate(context_text)

    assert isinstance(alert_output, str)
    assert len(alert_output.strip()) > 0

    # Semantic Query Filtering 
    filter_agent = QueryFilterAgent()
    query = "Blue truck events only"

    truck_event = "a blue pickup truck parked near the gate"
    person_event = "a man standing near the gate at night"

    assert filter_agent.is_relevant(query, truck_event) is True
    assert filter_agent.is_relevant(query, person_event) is False
