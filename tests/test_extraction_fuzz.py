"""Deterministic property-style fuzzing for the shared answer extractors.

Every case is generated from a fixed stdlib ``random.Random`` seed. A failure therefore
always reports the seed and iteration needed to reproduce it without third-party packages.
"""

import json
import random
import unittest

import quality_common as qc


SEED = 20261211
ROUNDS = 400
WHITESPACE = (" ", "  ", "\t", "\n", "\u00a0", "\u2003")
VALUE_WRAPPERS = (
    ("", ""),
    ("**", "**"),
    ("*", "*"),
    ("__", "__"),
    ("`", "`"),
    ('"', '"'),
    ("'", "'"),
)
NOISE = (
    "",
    "preliminary note",
    "noise; please ignore",
    "naïve façade",
    "東京・모스크바・🙂",
    "{unstructured}",
    "closing } punctuation",
    "---",
    "\n",
)


def whitespace(rng):
    return rng.choice(WHITESPACE)


def mixed_case(rng, text):
    return "".join(char.upper() if rng.random() < 0.5 else char.lower() for char in text)


def decorated(rng, value, *, parentheses=False):
    if parentheses and rng.random() < 0.25:
        value = f"({value})"
    left, right = rng.choice(VALUE_WRAPPERS)
    return f"{left}{value}{right}"


def noisy_response(rng, answer, *, fence=False):
    prefix = "".join(rng.choice(NOISE) + whitespace(rng) for _ in range(rng.randrange(3)))
    suffix = "".join(whitespace(rng) + rng.choice(NOISE) for _ in range(rng.randrange(3)))
    if fence and rng.random() < 0.4:
        language = rng.choice(("", "json", "text", "markdown"))
        answer = f"```{language}\n{answer}\n```"
    elif rng.random() < 0.3:
        left, right = rng.choice(VALUE_WRAPPERS[:5])
        answer = f"{left}{answer}{right}"
    return prefix + answer + suffix


def choice_response(rng, value="A"):
    marker = mixed_case(rng, rng.choice(("answer", "option")))
    separator = rng.choice((":", "-", ""))
    is_word = "is" + whitespace(rng) if rng.random() < 0.3 else ""
    answer = decorated(rng, value, parentheses=True)
    core = f"{marker}{whitespace(rng)}{is_word}{separator}{whitespace(rng)}{answer}"
    if rng.random() < 0.3:
        core += "."
    return noisy_response(rng, core, fence=True)


def gsm_response(rng):
    style = rng.randrange(3)
    value = decorated(rng, "42")
    if style == 0:
        core = f"####{whitespace(rng)}{value}"
    elif style == 1:
        core = f"{mixed_case(rng, 'answer')}{whitespace(rng)}:{whitespace(rng)}{value}"
    else:
        core = f"{mixed_case(rng, 'total')} is{whitespace(rng)}{value}"
    return noisy_response(rng, core, fence=True)


def json_response(rng, expected):
    items = list(expected.items())
    rng.shuffle(items)
    separators = rng.choice(((",", ":"), (", ", ": ")))
    payload = json.dumps(dict(items), ensure_ascii=False, separators=separators)
    decoy = json.dumps(
        {"decoy": "brace } and an escaped quote \"", "value": -1},
        ensure_ascii=False,
    )
    prefix = f"{decoy}{whitespace(rng)}" if rng.random() < 0.5 else ""
    return prefix + noisy_response(rng, payload, fence=True)


def needle_response(rng, value):
    marker = mixed_case(rng, rng.choice(("key", "label")))
    core = f"{marker}{whitespace(rng)}:{whitespace(rng)}{decorated(rng, value)}"
    return noisy_response(rng, core, fence=True)


def multi_needle_response(rng, values):
    marker = mixed_case(rng, "keys")
    rendered = []
    for value in values:
        separator = rng.choice((",", ";", " and "))
        rendered.extend((decorated(rng, value), separator))
    core = f"{marker}{whitespace(rng)}:{whitespace(rng)}{''.join(rendered)}"
    return noisy_response(rng, core, fence=True)


class ExtractionFuzzTests(unittest.TestCase):
    def assert_same_verdict(self, case, baseline_text, rendered, *, seed, iteration):
        baseline = qc.score(case, baseline_text)
        self.assertTrue(baseline[0], "the unwrapped baseline must be correct")
        with self.subTest(seed=seed, iteration=iteration, rendered=repr(rendered)):
            try:
                actual = qc.score(case, rendered)
            except Exception as error:
                self.fail(f"extractor raised {error!r}")
            self.assertEqual(actual, baseline)

    def test_choice_markers_survive_seeded_markdown_unicode_noise(self):
        seed = SEED + 1
        rng = random.Random(seed)
        case = {"category": "arc_challenge", "expected": "A"}
        for iteration in range(ROUNDS):
            self.assert_same_verdict(
                case, "Answer: A", choice_response(rng), seed=seed, iteration=iteration
            )

    def test_gsm_markers_survive_seeded_markdown_unicode_noise(self):
        seed = SEED + 2
        rng = random.Random(seed)
        case = {"category": "gsm8k", "expected": "42"}
        for iteration in range(ROUNDS):
            self.assert_same_verdict(
                case, "#### 42", gsm_response(rng), seed=seed, iteration=iteration
            )

    def test_json_objects_survive_seeded_fences_decoys_and_unicode(self):
        seed = SEED + 3
        rng = random.Random(seed)
        expected_values = (
            {"seconds": 8229, "mean": 7.5},
            {"ordered": ["fig", "pear", "plum"], "count": 3},
            {"letters": ["Ж", "水"], "text": "naïve 🙂"},
        )
        for iteration in range(ROUNDS):
            expected = rng.choice(expected_values)
            case = {"category": "instruction_json", "expected": expected}
            baseline = json.dumps(expected, ensure_ascii=False)
            self.assert_same_verdict(
                case, baseline, json_response(rng, expected), seed=seed, iteration=iteration
            )

    def test_single_and_multi_needle_markers_survive_seeded_noise(self):
        seed = SEED + 4
        rng = random.Random(seed)
        for iteration in range(ROUNDS):
            value = "K12345678Z"
            single = {"category": "long_context_16k", "expected": value}
            self.assert_same_verdict(
                single,
                f"Key: {value}",
                needle_response(rng, value),
                seed=seed,
                iteration=iteration,
            )
            values = ["K00000001Z", "K00000002Z", "K00000003Z"]
            multi = {"category": "long_context_multi_64k", "expected": values}
            self.assert_same_verdict(
                multi,
                "Keys: " + ", ".join(values),
                multi_needle_response(rng, values),
                seed=seed,
                iteration=iteration,
            )

    def test_closed_reasoning_prefix_cannot_override_the_final_answer(self):
        seed = SEED + 5
        rng = random.Random(seed)
        tags = (
            ("<think>", "</think>"),
            ("<ifm|think>", "</ifm|think>"),
            ("<ifm|think_fast>", "</ifm|think_fast>"),
        )
        candidates = (
            ({"category": "arc_challenge", "expected": "A"}, "Answer: A"),
            ({"category": "gsm8k", "expected": "42"}, "#### 42"),
            ({"category": "instruction_json", "expected": {"seconds": 8229}}, '{"seconds":8229}'),
            ({"category": "long_context_16k", "expected": "K12345678Z"}, "Key: K12345678Z"),
        )
        for iteration in range(ROUNDS):
            case, answer = rng.choice(candidates)
            open_tag, close_tag = rng.choice(tags)
            reasoning = f"{open_tag}Answer: B. #### -99. Key: K99999999Z. {{'wrong': True}}{close_tag}"
            rendered = reasoning + whitespace(rng) + noisy_response(rng, answer, fence=True)
            self.assert_same_verdict(case, answer, rendered, seed=seed, iteration=iteration)

    def test_unclosed_reasoning_never_reaches_an_embedded_answer(self):
        seed = SEED + 6
        rng = random.Random(seed)
        candidates = (
            ({"category": "arc_challenge", "expected": "A"}, "Answer: A"),
            ({"category": "gsm8k", "expected": "42"}, "#### 42"),
            ({"category": "instruction_json", "expected": {"seconds": 8229}}, '{"seconds":8229}'),
            ({"category": "long_context_16k", "expected": "K12345678Z"}, "Key: K12345678Z"),
        )
        for iteration in range(ROUNDS // 2):
            case, answer = rng.choice(candidates)
            rendered = rng.choice(("<think>", "<ifm|think_fast>")) + noisy_response(rng, answer)
            with self.subTest(seed=seed, iteration=iteration, rendered=repr(rendered)):
                self.assertEqual(qc.score(case, rendered), (False, None))

    def test_arbitrary_unicode_never_crashes_any_text_extractor(self):
        seed = SEED + 7
        rng = random.Random(seed)
        alphabet = tuple(
            "abzAZ019 *_`\"'\\{}[]()<>/:-.,#\n\t"
        ) + ("Ж", "水", "🙂", "\u00a0", "\u2003")
        injections = (
            "Answer: A",
            "#### 42",
            "Key: K12345678Z",
            "```json",
            "</think>",
            '{"seconds":8229}',
        )
        cases = (
            {"category": "arc_challenge", "expected": "A"},
            {"category": "gsm8k", "expected": "42"},
            {"category": "instruction_json", "expected": {"seconds": 8229}},
            {"category": "long_context_16k", "expected": "K12345678Z"},
            {"category": "long_context_multi_64k", "expected": ["K00000001Z", "K00000002Z"]},
        )
        for iteration in range(ROUNDS):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(160)))
            if rng.random() < 0.5:
                position = rng.randrange(len(text) + 1)
                text = text[:position] + rng.choice(injections) + text[position:]
            for case in cases:
                with self.subTest(seed=seed, iteration=iteration, category=case["category"]):
                    try:
                        correct, _ = qc.score(case, text)
                    except Exception as error:
                        self.fail(f"extractor raised {error!r} for {text!r}")
                    self.assertIsInstance(correct, bool)


if __name__ == "__main__":
    unittest.main()
