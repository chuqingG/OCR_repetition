"""Regression and boundary tests for the two datasets and two tokenizers."""

import csv
import io
import unittest
from collections import Counter
from hashlib import sha256

from adjacent_lines import summarize, windows
from paddle_collect import periodic_suffix, replay
from prepare import DATA, read_csv
from probe import selection
from protocol import LOOPS, SETTINGS, read, timing_order, transfer
from reproduce import reproduce
from review import article, triplet_hash
from score_glm import terms
from train import PLAN, check_plan


class Replication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables, cls.results = reproduce()

    def test_displayed_cells(self):
        # Checksums of the five CSV tables validated against 164 printed numeric cells.
        signatures = [
            "ed4c07170b2eba72cbd09e0485561bb139fea42542048ca143e134f40b25627b",
            "5ef4bb53f18289f3ccd60ef687ec265543836c2699a50888473966ea6e1a83cd",
            "9e5bbf02c71d70b7c47658d34db363b0e77c2fdab43563984e244b4865fc80fb",
            "e1e18ffb6308606aa6b7e0742e1edf2b97d2032b3f292760a29221f28cd56117",
            "0bf669fbc2c65bf42bcfb8a7eccdda5df5aec41d9f92767e223545e8ef8c75a4",
        ]
        for i, expected in enumerate(signatures, 1):
            stream = io.StringIO(newline="")
            rows = self.tables[i]
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
            self.assertEqual(
                sha256(stream.getvalue().encode("utf-8")).hexdigest(),
                expected,
                f"Table {i}",
            )

    def test_latency(self):
        result = self.results["timing"]
        self.assertEqual(
            (result["n"], result["requests"], result["exact"], result["warmup"]),
            (128, 1072, 1072, 16),
        )
        delay = result["settings"]["eos575"]
        self.assertEqual(round(delay["vs_cont"]["relative_pct"], 1), 36.4)
        self.assertEqual(round(delay["excess_three_s"], 2), 45.58)
        self.assertEqual(round(delay["excess_rest_s"], 2), -3.93)
        self.assertAlmostEqual(
            delay["excess_three_s"] + delay["excess_rest_s"], delay["excess_s"]
        )

    def test_heldout(self):
        h = self.results["heldout"]
        self.assertEqual(h["main"]["words"]["eligible"], 995)
        self.assertEqual(h["main"]["words"]["pairs"], 38129)
        self.assertEqual(round(h["main"]["words"]["diff"]["full"]["pp"], 2), 18.79)
        self.assertEqual(round(h["main"]["words"]["diff"]["shared"]["pp"], 2), -0.17)
        self.assertEqual(sum(x["exact"] for x in h["stability"].values()), 106)
        self.assertEqual(sum(x["same_count"] for x in h["stability"].values()), 119)
        self.assertEqual(sum(self.results["split_audit"]["compared"].values()), 33312)

    def test_consecutive_lines(self):
        a = self.results["adjacent_lines"]
        self.assertEqual((a["eligible_images"], a["eligible_pairs"]), (148, 635))
        self.assertEqual(
            (a["cont_all_penalty_none_images"], a["reverse_images"]), (29, 0)
        )
        self.assertEqual(a["same_pair_missing_without_penalty_images"], 27)
        self.assertEqual(a["both_decoders_stopped_with_eos_images"], 29)

    def test_term_overlap(self):
        for key, expected in (
            ("TextOCR", (697, 89, 21)),
            ("HierText", (21212, 4124, 594)),
        ):
            r = self.results["overlap"][key]
            self.assertEqual((r["shared"], r["cont_only"], r["rp575_only"]), expected)

    def test_paddle(self):
        p = self.results["paddle"]
        s = p["offset_steps"]["eos"]
        self.assertEqual((s["new_pairs"], s["lost_pairs"], s["tokens"]), (0, 0, 16904))
        self.assertEqual(
            (s["changed"], s["new_caps"], s["periodic_new_caps"]), (17, 17, 16)
        )
        self.assertEqual(p["conditions"]["eos575"]["hits"], 715)
        self.assertEqual(len(p["grid"]["base"]), 24)

    def test_supervision(self):
        self.assertEqual(self.results["training"]["supervised_ce_tokens"], 34326)
        self.assertEqual(len(selection(read(PLAN))), 111)
        with self.assertRaises(ValueError):
            check_plan({"split": "DEV", "steps": []})


class Boundaries(unittest.TestCase):
    def test_review_identity(self):
        rows = [
            dict(
                input_sha256="tensor",
                output_token_ids=[k],
                delivered_output="<img>",
                stop_reason="eos",
            )
            for k in range(3)
        ]
        archive = triplet_hash(rows)
        self.assertNotEqual(archive, triplet_hash(rows[::-1]))
        rows[1]["delivered_output"] = "<script>"
        self.assertNotEqual(archive, triplet_hash(rows))
        html = article(1, "image.jpg", rows, None)
        self.assertNotIn("<script>", html)
        self.assertNotIn("Archived judgments", html)
        self.assertIn("fresh review", html)

    def test_schedule(self):
        order = timing_order(transfer())
        first = [r for r in order if r[0] == 0]
        self.assertEqual(len(set(first)), 1024)
        for i in range(0, len(first), 64):
            for j in range(8):
                self.assertEqual(
                    {r[2] for r in first[i + j : i + 64 : 8]}, set(SETTINGS)
                )
        self.assertEqual(
            Counter(i for rep, i, _ in order if rep), Counter({i: 16 for i in LOOPS})
        )
        self.assertEqual(
            [int(x["rank"]) for x in read_csv(DATA / "paddle_panel.csv")], transfer()
        )

    def test_new_omission_elsewhere(self):
        # The two conditions can miss different line pairs on the very same image.
        one = (7, 0, 2, 4, 4, 2, 0, "eos", "eos")
        two = (7, 1, 2, 4, 4, 0, 2, "eos", "eos")
        a = summarize([one, two])
        self.assertEqual(a["same_pair_missing_without_penalty_images"], 0)
        with self.assertRaises(ValueError):
            summarize([one, one])

    def test_line_eligibility(self):
        def word(t, h=20):
            return dict(text=t, legible=True, vertices=[[0, 0], [5, h]])

        l1 = {"words": [word("ONEA"), word("twob"), word("SIGN"), word("tiny", 19)]}
        l2 = {"words": [word("third"), word("fourth"), word("sign"), word("1234")]}
        ann = dict(image_height=100, paragraphs=[dict(lines=[l1, l2])])
        self.assertEqual(
            list(windows(ann, 100)), [(0, 0, {"onea", "twob", "third", "fourth"})]
        )
        self.assertEqual(list(windows(ann, 99)), [])
        ann["paragraphs"] = [dict(lines=[l1]), dict(lines=[l2])]
        self.assertEqual(list(windows(ann, 100)), [])

    def test_equal_counts_different_words(self):
        record = terms(
            "TextOCR", 1, {"rose", "lily"}, {"cont": {"rose"}, "rp575": {"lily"}}
        )
        self.assertEqual(
            (record["shared"], record["cont_only"], record["rp575_only"]), (0, 1, 1)
        )

    def test_paddle_boundaries(self):
        self.assertEqual(replay([(4, 1, 2)], 1), [2])
        self.assertEqual(replay([(1, 1, 2), (8, 1, 2)], 1), [1, 2])
        self.assertEqual(periodic_suffix([9, 7] * 63), (0, 0))
        self.assertEqual(periodic_suffix([9, 7] * 64), (128, 2))


if __name__ == "__main__":
    unittest.main()
