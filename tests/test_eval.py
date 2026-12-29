"""CPU unit tests for `haiku_lab.eval`."""

from haiku_lab.eval import (
    FORGETTING_PROMPTS,
    Telemetry,
    compare_reports,
    evaluate_forgetting,
    evaluate_generations,
    load_report_json,
    save_report_json,
)

GOOD_HAIKU = (
    "Soft rain taps the glass\n"
    "Gold leaves drift down the wet street\n"
    "Cold wind wakes the night"
)
BAD_REPEAT = "moon moon moon moon\nmoon moon moon moon\nmoon moon moon moon"


def test_evaluate_generations_and_json_roundtrip(tmp_path):
    prompts = ["p1", "p2"]
    gens = [GOOD_HAIKU, BAD_REPEAT]
    tel = Telemetry(wall_clock_sec=1.5, tokens_generated=45, tokens_per_sec=30.0, peak_vram_mb=None)
    rep = evaluate_generations(
        "UnitTestModel",
        prompts,
        gens,
        forgetting_results=(0.8, {"arithmetic": True}),
        telemetry=tel,
    )

    assert rep.strict_575_rate == 0.5
    assert rep.line_count_acc == 1.0
    assert rep.repeated_line_rate == 0.5
    assert rep.degeneration_rate == 0.5
    assert rep.mae_overall is not None and rep.mae_overall > 0.0
    assert rep.topic_adherence is not None
    assert rep.topic_adherence_method == "lexical"

    out_path = tmp_path / "report.json"
    save_report_json(rep, out_path)
    reloaded = load_report_json(out_path)
    assert reloaded.model_name == rep.model_name
    assert reloaded.strict_575_rate == rep.strict_575_rate
    assert reloaded.topic_adherence == rep.topic_adherence

    md = compare_reports([reloaded])
    assert "| UnitTestModel |" in md
    assert "Topic ↑" in md
    assert "50.0%" in md

    # Backward compatibility with legacy JSON files saved before topic_adherence existed.
    import json
    legacy = json.loads(out_path.read_text(encoding="utf-8"))
    legacy.pop("topic_adherence", None)
    legacy.pop("topic_adherence_method", None)
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded_legacy = load_report_json(legacy_path)
    assert loaded_legacy.topic_adherence is None
    assert "—" in compare_reports([loaded_legacy])


def test_evaluate_forgetting_scores_expected_answers():
    answers = {
        FORGETTING_PROMPTS[0].prompt: "42",
        FORGETTING_PROMPTS[1].prompt: "Paris",
        FORGETTING_PROMPTS[2].prompt: "Red, blue, and yellow.",
        FORGETTING_PROMPTS[3].prompt: "No, that does not follow.",
        FORGETTING_PROMPTS[4].prompt: "H2O",
    }
    acc, details = evaluate_forgetting(lambda p: answers[p])
    assert acc == 1.0
    assert all(details.values())
