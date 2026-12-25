import json

import httpx
import pytest

from aomma.backends import vlm
from aomma.backends.vlm import OllamaVLM

ANSWER = {"message": {"role": "assistant", "content": "{}"}, "prompt_eval_count": 10, "eval_count": 2}


def _post_with(monkeypatch, replies):
    """Make httpx.post give `replies` in turn: an exception is raised, a dict is answered."""
    calls = []

    def post(url, json, timeout):
        calls.append(timeout)
        reply = replies[len(calls) - 1]
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(200, json=reply, request=httpx.Request("POST", url))

    monkeypatch.setattr(vlm.httpx, "post", post)
    return calls


def test_a_question_is_capped_at_a_few_minutes_in_all():
    t = vlm.TIMEOUT
    assert t.connect + t.write + t.pool + t.read == vlm.TIMEOUT_TOTAL_S <= 300


def test_a_question_that_times_out_is_asked_again(monkeypatch, capsys):
    calls = _post_with(monkeypatch, [httpx.ReadTimeout("timed out"), ANSWER])

    text, usage = OllamaVLM("http://ollama.test", "qwen").ask(b"jpeg", "prompt", {})

    assert text == "{}"
    assert usage.output_tokens == 2
    assert calls == [vlm.TIMEOUT, vlm.TIMEOUT]
    assert "asking again" in capsys.readouterr().out


def test_a_question_that_times_out_twice_is_answered_the_third_time(monkeypatch):
    calls = _post_with(monkeypatch, [httpx.WriteTimeout("timed out"), httpx.ReadTimeout("timed out"), ANSWER])

    text, _ = OllamaVLM("http://ollama.test", "qwen").ask(b"jpeg", "prompt", {})

    assert text == "{}"
    assert len(calls) == 3


def test_a_question_that_times_out_three_times_fails(monkeypatch):
    timeouts = [httpx.ReadTimeout("timed out")] * 3
    calls = _post_with(monkeypatch, [*timeouts, ANSWER])

    with pytest.raises(httpx.ReadTimeout):
        OllamaVLM("http://ollama.test", "qwen").ask(b"jpeg", "prompt", {})
    assert len(calls) == 3


def test_other_failures_are_not_retried(monkeypatch):
    calls = _post_with(monkeypatch, [httpx.ConnectError("refused"), ANSWER])

    with pytest.raises(httpx.ConnectError):
        OllamaVLM("http://ollama.test", "qwen").ask(b"jpeg", "prompt", {})
    assert len(calls) == 1


def _options_sent(monkeypatch, model):
    sent = []

    def post(url, json, timeout):
        sent.append(json["options"])
        return httpx.Response(200, json=ANSWER, request=httpx.Request("POST", url))

    monkeypatch.setattr(vlm.httpx, "post", post)
    model.ask(b"jpeg", "prompt", {})
    return sent[0]


def test_a_run_answers_at_temperature_zero(monkeypatch):
    assert _options_sent(monkeypatch, OllamaVLM("http://ollama.test", "qwen")) == {"temperature": 0}


def test_a_noise_draw_is_sampled_with_its_seed(monkeypatch):
    model = OllamaVLM("http://ollama.test", "qwen", sampling=vlm.noise_sampling(3))
    assert _options_sent(monkeypatch, model) == {"temperature": vlm.NOISE_TEMPERATURE, "seed": 3}


def test_the_run_manifest_sets_a_noise_draw(tmp_path, monkeypatch):
    import json

    from aomma.config import DEFAULT_CONFIG, load_config
    from aomma.services import vlm_for

    (tmp_path / "run.json").write_text(json.dumps({"vlm_sampling": vlm.noise_sampling(5)}))
    config = load_config(DEFAULT_CONFIG)
    if config.vlms[config.vlm].backend != "ollama":
        pytest.skip("the configured VLM is not local")
    assert vlm_for(config, None, tmp_path).options == {"temperature": vlm.NOISE_TEMPERATURE, "seed": 5}
    (tmp_path / "run.json").write_text("{}")
    assert vlm_for(config, None, tmp_path).options == {"temperature": 0}


def test_claude_code_reply_and_usage_from_the_result_line():
    from aomma.backends.vlm import parse_claude_code

    stdout = "\n".join(json.dumps(line) for line in [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"model": "claude-opus-5-5"}},
        {"type": "result", "subtype": "success", "is_error": False, "structured_output": {"kind": "shelf"},
         "modelUsage": {"claude-opus-5-5": {"inputTokens": 2, "outputTokens": 54, "cacheReadInputTokens": 10,
                                            "cacheCreationInputTokens": 1993}}},
    ])
    text, usage = parse_claude_code(stdout, "", 2.71)
    assert json.loads(text) == {"kind": "shelf"}
    assert (usage.model, usage.input_tokens, usage.output_tokens, usage.seconds, usage.billed) == (
        "claude-opus-5-5", 2005, 54, 2.7, False)


def test_claude_code_failure_raises():
    from aomma.backends.vlm import parse_claude_code

    error = json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True,
                        "result": "usage limit reached"})
    with pytest.raises(RuntimeError, match="usage limit"):
        parse_claude_code(error, "", 1.0)
    with pytest.raises(RuntimeError, match="no result"):
        parse_claude_code("", "not signed in", 1.0)
