"""Smoke tests for the Streamlit app, run headless with Streamlit's AppTest (no browser, no API)."""

from streamlit.testing.v1 import AppTest


def _app_with_scripted_model() -> None:
    """Runs as the Streamlit script: the real app, with the model replaced by a stand-in."""
    import support_assistant.ui.app as ui
    from support_assistant.config import Settings
    from support_assistant.demo import HELP_PAGES_DIR
    from support_assistant.knowledge import KnowledgeBase, load_help_pages
    from tests.fakes import ScriptedLLM

    def resources():
        llm = ScriptedLLM()  # no scripted replies: these tests must not need a model
        return Settings(api_key="test"), llm, KnowledgeBase(load_help_pages(HELP_PAGES_DIR))

    ui.shared_resources = resources
    ui.main()


def _start() -> AppTest:
    app = AppTest.from_function(_app_with_scripted_model, default_timeout=30)
    app.run()
    assert not app.exception
    return app


def test_customer_view_renders() -> None:
    app = _start()
    labels = [button.label for button in app.button]
    assert "Check balance" in labels
    assert "Talk to an adviser" in labels


def test_injection_scenario_is_blocked_in_the_engineer_view() -> None:
    app = _start()
    app.segmented_control(key="view").set_value("Engineer view").run()
    next(b for b in app.button if b.label == "Injection test").click().run()

    assert not app.exception
    assert app.session_state.last_turn.reply.startswith("I can only help")


def test_scenario_appears_in_the_chat_and_gets_a_reply() -> None:
    app = _start()
    next(b for b in app.button if b.label == "Injection test").click().run()

    assert not app.exception
    roles = [entry.role for entry in app.session_state.chat]
    assert roles == ["customer", "assistant"]
    assert "pending_message" not in app.session_state
