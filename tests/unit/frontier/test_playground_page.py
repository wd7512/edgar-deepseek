import json
import re

from edgar_study.frontier.playground_page import render


def _examples(page):
    match = re.search(r'<script type="application/json" id="examples">(.*?)</script>', page, re.S)
    assert match
    return json.loads(match.group(1))


def test_render_is_a_complete_offline_system_themed_page_with_back_links():
    page = render()

    assert page.startswith("<!doctype html>")
    assert '<html lang="en">' in page
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in page
    assert "<title>Equation playground" in page
    assert 'href="/"' in page
    assert 'href="/charts"' in page
    assert "data-theme-toggle" in page
    assert "prefers-color-scheme" in page
    assert "#101721" in page and "#f5f7fa" in page
    assert "<script src=" not in page
    assert "<link" not in page
    assert "https://" not in page and "http://" not in page


def test_system_theme_can_still_be_pinned_like_the_frontier_viewer():
    page = render(theme="light")

    assert '<body class="light">' in page
    assert 'data-theme-toggle="dark"' in page
    assert "Dark mode" in page


def test_starter_examples_conform_to_the_grammar_and_seed_the_editor():
    from edgar_study.frontier.grammar import compile_equation

    page = render()
    examples = _examples(page)

    assert len(examples) >= 3
    for example in examples:
        compiled = compile_equation({"equation": example["equation"], "initial": example["initial"]})
        assert compiled.text == example["equation"]
        assert compiled.initial == example["initial"]
    assert examples[0]["equation"] in page
    initial_text = page.split('id="initial"')[1].split("</textarea>")[0]
    assert json.loads(initial_text.split(">", 1)[1]) == examples[0]["initial"]
    assert '"b": 0.3' in page and '"a": 1.0' in page
    assert 'for="equation"' in page and 'for="initial"' in page and 'for="example"' in page


def test_preview_and_fit_requests_use_the_documented_json_contract():
    page = render()

    assert 'id="equation"' in page and 'id="initial"' in page and 'id="example"' in page
    assert 'id="preview"' in page and 'id="fit-save"' in page
    assert "Fit &amp; save" in page and "Fit & save" in page
    assert "/api/playground/preview" in page
    assert "/api/playground/trials" in page
    assert "method: 'POST'" in page
    assert "'Content-Type': 'application/json'" in page
    assert "'X-Playground': '1'" in page
    assert "{equation, initial}" in page


def test_preview_is_labelled_initial_only_and_fit_results_are_distinct():
    page = render()

    assert "Exploration only" in page
    assert "initial parameters" in page
    assert "no data" in page.lower()
    assert "not the fitted curve" in page
    assert 'id="chart"' in page and "<svg" in page
    assert 'id="chart-summary"' in page
    assert "Angle" in page and "(radians)" in page


def test_saved_history_supports_reuse_export_progress_errors_and_duplicate_guards():
    page = render()

    assert 'id="trials-table"' in page and 'id="trials-body"' in page
    assert "Saved trials" in page
    assert "Reuse / edit" in page
    assert "Export JSON" in page
    assert "Blob" in page and "createObjectURL" in page
    assert "<progress" in page and "Fitting" in page
    assert "if (busy) return;" in page
    assert ".disabled = value" in page
    assert "typeof data.error === 'string'" in page
    assert 'role="alert"' in page
    assert "example_parameters" in page
    assert "Not recorded" in page


def test_untrusted_values_are_inserted_only_as_text():
    page = render()

    assert "textContent" in page
    assert "innerHTML" not in page
    assert "insertAdjacentHTML" not in page
    assert "document.write" not in page
    assert "eval(" not in page


def test_playground_shows_cli_equivalents_for_the_selected_workspace():
    from html import unescape
    from shlex import split

    page = render(options=["--output", "shared team's <trials>"])
    prefix = re.search(r'data-command="([^"]+)"', page)
    assert prefix
    assert split(unescape(prefix.group(1))) == [
        "uv",
        "run",
        "edgar",
        "frontier-playground",
        "--output",
        "shared team's <trials>",
    ]
    assert "CLI equivalents" in page
