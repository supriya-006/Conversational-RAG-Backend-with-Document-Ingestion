import json

from httpx import AsyncClient

from tests.conftest import ScriptedLLM

_POLICY = (
    "Our remote work policy allows employees to work from home three days a week. "
    "The company also provides a yearly learning budget."
)


def _analysis(intent: str = "question", query: str = "", **slots: object) -> str:
    return json.dumps(
        {"intent": intent, "standalone_query": query, "cancel_booking": False, **slots}
    )


async def _upload_policy(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload", files={"file": ("policy.txt", _POLICY.encode(), "text/plain")}
    )
    assert response.status_code == 201


async def test_question_is_answered_from_retrieved_context(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    await _upload_policy(client)
    llm.analyses = [_analysis(query="What is the remote work policy?")]
    llm.answer = "Three days a week from home."

    response = await client.post(
        "/chat", json={"message": "What is the remote work policy?"}
    )

    body = response.json()
    assert response.status_code == 200
    assert body["intent"] == "question"
    assert body["reply"] == "Three days a week from home."
    assert body["sources"][0]["filename"] == "policy.txt"
    final_prompt = llm.calls[-1][-1]["content"]
    assert "remote work policy" in final_prompt


async def test_question_without_matching_documents(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    llm.analyses = [_analysis(query="quantum chromodynamics")]

    body = (await client.post("/chat", json={"message": "quantum chromodynamics"})).json()

    assert body["sources"] == []
    assert "couldn't find" in body["reply"]
    assert len(llm.calls) == 1  # only the analysis call, no generation


async def test_multi_turn_memory_reaches_the_model(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    await _upload_policy(client)
    llm.analyses = [
        _analysis(query="What is the remote work policy?"),
        _analysis(query="How many days of remote work are allowed per week?"),
    ]
    first = (await client.post("/chat", json={"message": "Remote work policy?"})).json()
    session_id = first["session_id"]

    await client.post(
        "/chat", json={"session_id": session_id, "message": "How many days a week?"}
    )

    followup_messages = llm.calls[-1]
    contents = [message["content"] for message in followup_messages]
    assert any("Remote work policy?" in content for content in contents)
    assert any(content == "stubbed answer" for content in contents)

    history = (await client.get(f"/chat/{session_id}/history")).json()
    assert [m["role"] for m in history["messages"]] == [
        "user", "assistant", "user", "assistant"
    ]

    assert (await client.delete(f"/chat/{session_id}")).status_code == 204
    cleared = (await client.get(f"/chat/{session_id}/history")).json()
    assert cleared["messages"] == []


async def test_booking_collected_across_turns_and_stored(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    llm.analyses = [
        _analysis("booking", name="Asha Rai"),
        _analysis("booking", email="asha@example.com", date="2030-03-11"),
        _analysis("booking", time="14:30"),
    ]

    first = (await client.post("/chat", json={"message": "Book an interview, I'm Asha Rai"})).json()
    session_id = first["session_id"]
    assert first["booking"] is None
    assert "email" in first["reply"]

    second = (
        await client.post(
            "/chat", json={"session_id": session_id, "message": "asha@example.com, 11 March"}
        )
    ).json()
    assert second["booking"] is None
    assert "time" in second["reply"]

    third = (
        await client.post("/chat", json={"session_id": session_id, "message": "2:30pm"})
    ).json()
    assert third["booking"]["name"] == "Asha Rai"
    assert third["booking"]["interview_date"] == "2030-03-11"
    assert third["booking"]["interview_time"] == "14:30:00"

    stored = (await client.get("/bookings")).json()
    assert len(stored) == 1 and stored[0]["email"] == "asha@example.com"


async def test_invalid_booking_details_are_rejected(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    llm.analyses = [
        _analysis("booking", name="Asha Rai", email="not-an-email", date="2020-01-01", time="10:00"),
    ]

    body = (await client.post("/chat", json={"message": "book it"})).json()

    assert body["booking"] is None
    assert "email address doesn't look valid" in body["reply"]
    assert "already passed" in body["reply"]
    assert (await client.get("/bookings")).json() == []


async def test_same_day_slot_in_the_past_is_rejected(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    llm.analyses = [
        _analysis(
            "booking", name="Asha Rai", email="a@example.com", date="2030-03-04", time="08:00"
        ),
    ]

    body = (await client.post("/chat", json={"message": "today 8am"})).json()

    assert body["booking"] is None
    assert "time has already passed" in body["reply"]


async def test_cancel_discards_draft(client: AsyncClient, llm: ScriptedLLM) -> None:
    llm.analyses = [
        _analysis("booking", name="Asha Rai"),
        json.dumps({"intent": "booking", "standalone_query": "", "cancel_booking": True}),
        _analysis("booking", email="a@example.com", date="2030-03-11", time="10:00"),
    ]
    session_id = (await client.post("/chat", json={"message": "book, Asha Rai"})).json()["session_id"]
    await client.post("/chat", json={"session_id": session_id, "message": "never mind"})

    body = (
        await client.post("/chat", json={"session_id": session_id, "message": "email a@example.com"})
    ).json()

    # Name was discarded with the draft, so the booking cannot complete.
    assert body["booking"] is None
    assert "name" in body["reply"]


async def test_question_during_booking_gets_a_reminder(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    await _upload_policy(client)
    llm.analyses = [
        _analysis("booking", name="Asha Rai"),
        _analysis("question", query="remote work policy"),
    ]
    session_id = (await client.post("/chat", json={"message": "book, Asha Rai"})).json()["session_id"]

    body = (
        await client.post(
            "/chat", json={"session_id": session_id, "message": "what is the remote work policy?"}
        )
    ).json()

    assert body["intent"] == "question"
    assert "I still need" in body["reply"]


async def test_malformed_analysis_falls_back_to_question(
    client: AsyncClient, llm: ScriptedLLM
) -> None:
    llm.analyses = ["this is not json"]

    response = await client.post("/chat", json={"message": "hello there"})

    assert response.status_code == 200
    assert response.json()["intent"] == "question"


async def test_validation_errors(client: AsyncClient) -> None:
    assert (await client.post("/chat", json={"message": ""})).status_code == 422
