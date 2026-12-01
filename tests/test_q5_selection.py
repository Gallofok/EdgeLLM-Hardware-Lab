"""Head-to-head selection runner and rule; fixture software checks only, no Pi."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.integration.selection_e2e import (
    CANDIDATES,
    ORDERS,
    PROTOCOL,
    RULE,
    accepted_hashes,
    execute,
    generate,
    plan,
    summarize,
    verdict,
)
from scripts.pi.common import ROOT


def group(phase, threads, d_p=1.0, d_a=1.0, p_o=1.15, a_o=1.15, d_o=1.15):
    def ratio(value):
        return dict(pairs=[value] * 4, mean=value, sd=0.0, pairs_above_one=4 * (value > 1))

    return dict(
        phase=phase,
        threads=threads,
        ratios={
            "dispatch/plain": ratio(d_p),
            "dispatch/adaptive": ratio(d_a),
            "plain/original": ratio(p_o),
            "adaptive/original": ratio(a_o),
            "dispatch/original": ratio(d_o),
        },
    )


def summary(changes=None):
    groups = [group(p, t) for p in ("prefill", "decode") for t in (1, 2, 4)]
    for (phase, threads), values in (changes or {}).items():
        groups = [
            group(phase, threads, **values) if (g["phase"], g["threads"]) == (phase, threads) else g
            for g in groups
        ]
    return dict(
        groups=groups, throttled_raw=["0x0"], current_throttle_flags=[], missing_throttle_samples=0
    )


class SelectionPlanTests(unittest.TestCase):
    def test_orders_form_a_williams_square(self):
        self.assertEqual({o[0] for o in ORDERS}, set("OPAD"))
        for o in ORDERS:
            self.assertEqual(sorted(o), sorted("OPAD"))
        successions = [o[i : i + 2] for o in ORDERS for i in range(3)]
        self.assertEqual(len(successions), 12)
        self.assertEqual(len(set(successions)), 12)

    def test_plan_size_and_alternating_thread_order(self):
        p = plan()
        self.assertEqual(len(p), 12)
        self.assertEqual(sum(len(s["order"]) for s in p), 48)
        for session in range(4):
            threads = [s["threads"] for s in p if s["session"] == session]
            self.assertEqual(threads, [1, 2, 4] if session % 2 == 0 else [4, 2, 1])
        for t in (1, 2, 4):
            firsts = [s["order"][0] for s in p if s["threads"] == t]
            self.assertEqual(sorted(firsts), sorted(["original", *CANDIDATES]))

    def test_candidates_point_at_accepted_135m_captures(self):
        pin = json.loads((ROOT / "config/versions.json").read_text())
        for v in CANDIDATES:
            hashes, versions = accepted_hashes(v)
            self.assertEqual(versions, pin)
            self.assertIn("compatible/libggml-cpu.so", hashes)


class SelectionRuleTests(unittest.TestCase):
    def test_dispatch_kept_when_never_below_the_floor(self):
        d = verdict(summary({("decode", 4): dict(d_p=0.99, d_a=0.9901)}))
        self.assertEqual((d["outcome"], d["chosen"]), ("keep_dispatch", "dispatch"))
        self.assertEqual(d["dispatch_shortfalls"], [])

    def test_one_shortfall_drops_dispatch_and_picks_by_geometric_mean(self):
        d = verdict(summary({("prefill", 1): dict(d_p=0.985, p_o=1.20, a_o=1.10)}))
        self.assertEqual(d["chosen"], "plain")
        self.assertEqual(len(d["dispatch_shortfalls"]), 1)
        self.assertEqual(d["dispatch_shortfalls"][0]["against"], "plain")
        d = verdict(summary({("decode", 2): dict(d_a=0.97, p_o=1.10, a_o=1.12)}))
        self.assertEqual(d["outcome"], "keep_adaptive")

    def test_unclean_conditions_decide_nothing(self):
        for change in (
            dict(throttled_raw=["0x0", "0x80000"]),
            dict(current_throttle_flags=["soft_temperature_limit_now"]),
            dict(missing_throttle_samples=1),
            dict(throttled_raw=[]),
        ):
            s = dict(summary(), **change)
            d = verdict(s)
            self.assertEqual((d["outcome"], d["chosen"]), ("no_decision_unclean_conditions", None))

    def test_incomplete_matrix_is_refused(self):
        s = summary()
        s["groups"].pop()
        with self.assertRaises(ValueError):
            verdict(s)
        s = summary()
        s["groups"][0]["ratios"]["dispatch/plain"]["pairs"].pop()
        with self.assertRaises(ValueError):
            verdict(s)

    def test_rule_matches_the_document(self):
        text = (ROOT / "docs/q5_selection.md").read_text()
        self.assertIn("at least 0.99", text)
        self.assertIn("OPDA, PAOD, ADPO, DOAP", text)
        self.assertEqual(RULE["mean_paired_ratio_at_least"], 0.99)
        self.assertEqual(PROTOCOL["orders"], ["OPDA", "PAOD", "ADPO", "DOAP"])
        self.assertIn("55 degrees Celsius or less", text)
        self.assertEqual(PROTOCOL["cool_to_c"], 55.0)
        self.assertEqual(RULE["clean_throttle_raw"], ["0x0"])


class SelectionFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temporary.name)
        cls.source = cls.directory / "fixture"
        execute(cls.source, {v: ROOT / "build/unused" for v in CANDIDATES}, fixture=True)
        cls.manifest = (cls.source / "manifest.json").read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def tearDown(self):
        (self.source / "manifest.json").write_bytes(self.manifest)

    def test_fixture_report_is_labelled_and_never_decides(self):
        result = generate(self.source, self.directory / "report")
        self.assertEqual(result["formal_processes"], 48)
        self.assertEqual(result["formal_native_repetitions"], 288)
        self.assertEqual(result["decision"]["outcome"], "no_decision_unclean_conditions")
        self.assertIn("Fixture synthetic", (self.directory / "report/selection.md").read_text())
        for g in result["groups"]:
            self.assertGreater(g["ratios"]["dispatch/original"]["mean"], 1)

    def test_altered_manifest_or_evidence_fails(self):
        original = json.loads(self.manifest)
        for change in (
            lambda m: m["sessions"].pop(),
            lambda m: m["sessions"][0]["runs"].reverse(),
            lambda m: m["sessions"][0]["runs"][0].update(audit=True),
            lambda m: m["rule"].update(mean_paired_ratio_at_least=0.95),
        ):
            m = copy.deepcopy(original)
            change(m)
            (self.source / "manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                summarize(self.source)
        (self.source / "manifest.json").write_bytes(self.manifest)
        raw = self.source / original["sessions"][0]["runs"][0]["raw"]
        saved = raw.read_bytes()
        try:
            raw.write_text("tampered")
            with self.assertRaises(ValueError):
                summarize(self.source)
        finally:
            raw.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
