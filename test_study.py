"""Smoke tests and numerical checks against the original TextOCR development analysis."""

import importlib.util
import unittest

from analyze import analyze
from decoding import EOS, replay
from prepare import completed, content, relation, terminal_copies


class Boundaries(unittest.TestCase):
    def test_words(self):
        self.assertEqual(completed("PARKING ＬＯＴ park", "park"), set())
        self.assertEqual(completed("PARKING ＬＯＴ park", "parking lot"), {"parking", "lot"})
        self.assertEqual(completed("one ONE One"), {"one"})

    def test_prefixes(self):
        for right, expected in [
            ([1], "short"),
            ([1, 2], "same"),
            ([1, 3], "fork"),
            ([1, 2, 3], "long"),
        ]:
            self.assertEqual(relation([1, 2], right), expected)
        self.assertEqual(terminal_copies([9, 1, 2, 1, 2, 1, 2]), 3)

    def test_ties_and_length(self):
        # Ties are decided by token ID, including when EOS has the smaller ID.
        trace = [(3, 1.0, EOS[1], 2.0), (60000, 1.0, EOS[0], 2.0)]
        self.assertEqual(replay(trace, 0, 2), ([EOS[1]], "eos"))
        self.assertEqual(replay(trace, 1, 2), ([3, EOS[0]], "eos"))
        self.assertEqual(replay(trace, 2, 2), ([3, 60000], "length"))
        self.assertEqual(content([3, EOS[0]], "eos"), [3])
        with self.assertRaises(ValueError):
            replay(trace, 2)
        with self.assertRaises(ValueError):
            content([3], "length")


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = analyze()

    def test_training_and_review(self):
        table = self.r["table1"]
        self.assertEqual(
            [round(r["coverage_pct"], 2) for r in table.values()], [68.06, 68.31, 58.52, 69.85]
        )
        self.assertEqual([table[k]["accepted"] for k in ("ce", "ul", "cont")], [244, 238, 246])
        self.assertEqual(self.r["reviewed"], 737)
        self.assertEqual(self.r["paired_review"]["changed"], 690)
        self.assertEqual(self.r["paired_review"]["unchanged_reviewed"], 47)
        self.assertEqual(self.r["paired_review"]["unchanged_unreviewed"], 286)
        review = self.r["table2"]
        self.assertEqual(review["ul_early"]["high_confirmed"], 104)
        self.assertEqual(review["cont_early"].get("high_confirmed", 0), 0)
        self.assertEqual(review["cont_new"]["unresolved"], 140)
        self.assertEqual(review["cont_new"]["high_confirmed"], 1)
        self.assertEqual(self.r["paired_review"]["shared_high_repairs"], [89, 601, 760, 979])
        self.assertEqual(self.r["paired_review"]["ul_loss_destinations"]["high_confirmed"], 7)
        self.assertEqual(self.r["probes"]["visible_continue"]["cont"]["eos_up"], 8)

    def test_coverage_and_prefixes(self):
        w = self.r["coverage"]["w4"]
        self.assertEqual(
            (w["images"], w["pairs"], w["net_matches"], w["shared_matches"]), (912, 12163, 2189, -28)
        )
        self.assertEqual(
            [round(w[k]["pp"], 2) for k in ("full", "shared", "tail")], [11.33, -0.46, 11.79]
        )
        self.assertEqual([round(v, 2) for v in w["shared"]["ci"]], [-1.08, 0.15])
        self.assertEqual(w["divergent_final_gains"], dict(total=130, tied=74, behind=28))
        p = self.r["prefix"]
        self.assertEqual(
            (p["unreachable_at_least"], p["changed"], p["normalized_forks"]), (251, 615, 178)
        )
        self.assertEqual(self.r["table3"]["fork"]["net"], 1217)

    def test_fixed_transfer(self):
        fit = self.r["calibration"]
        self.assertEqual((fit["cost_offset"], fit["coverage_offset"]), (4.75, 5.75))
        table = self.r["table4"]
        self.assertEqual(table["cont"]["eligible"], 119)
        self.assertEqual(
            [row["tokens"] for row in table.values()], [6241, 4457, 5910, 9088, 4118, 5613, 5812, 6363]
        )
        self.assertEqual(
            [row["matches"] for row in table.values()], [781, 637, 717, 729, 600, 713, 718, 786]
        )
        self.assertEqual(table["ul+5.75"]["extra_on_caps"], 3007)
        self.assertEqual(table["ul+5.75"]["extra_elsewhere"], -282)
        self.assertEqual(table["ul+5.75+rp"]["caps"], 0)
        c = self.r["costs"]
        self.assertEqual(
            (round(c["excess_pct"], 1), c["rp_deficit"], c["original_deficit"]), (42.8, 68, 57)
        )
        self.assertEqual(c["capped_terminal_pairs"], {"197": 69, "595": 434, "839": 506})
        before, after = c["capped_before_after_rp"]
        self.assertEqual((before["tokens"], after["tokens"]), (3072, 89))
        self.assertEqual(before["hits"], after["hits"])
        self.assertEqual(before["hits"], c["cont_on_same_images"]["hits"])
        self.assertEqual(c["largest_rp_deficit"], {"rank": 9, "matches": 27})


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch checks")
class Objectives(unittest.TestCase):
    def test_update(self):
        from types import SimpleNamespace

        import torch
        from interventions import anchor, example, train

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(8, 2)
                self.lm_head = torch.nn.Linear(2, max(EOS) + 1, bias=False)

            def model(self, input_ids, **kwargs):
                return SimpleNamespace(last_hidden_state=self.embed(input_ids))

        prompt = dict(
            input_ids=torch.tensor([[1, 2]]),
            attention_mask=torch.ones(1, 2, dtype=torch.long),
            mm_token_type_ids=torch.zeros(1, 2, dtype=torch.long),
            image_grid_thw=torch.ones(1, 3, dtype=torch.long),
            pixel_values=torch.zeros(1, 3),
        )
        positive = example(prompt, [3, 4], [1])
        visible = anchor(prompt, [3], 4)
        self.assertEqual(visible["input_ids"].tolist(), [[1, 2, 3]])
        self.assertEqual(positive["labels"].tolist(), [-100, -100, -100, 4])
        step = dict(
            split="TRAIN",
            ce=[positive] * 20,
            guard=[visible] * 3,
            negative=anchor(prompt, [3], 5),
            visible=[visible, anchor(prompt, [4], 6)],
        )
        for arm in ("ce", "ul", "cont"):
            torch.manual_seed(0)
            model = Tiny()
            before = model.embed.weight.detach().clone()
            self.assertGreater(train(model, [step], arm, pad=0)[0], 0)
            self.assertFalse(torch.equal(before, model.embed.weight))
        with self.assertRaisesRegex(ValueError, "Evaluation data"):
            train(model, [dict(step, split="DEV")], "ce", pad=0)

    def test_objectives(self):
        import torch
        from interventions import continuation, unlikelihood

        z = torch.zeros(1, max(EOS) + 1, requires_grad=True)
        y = torch.tensor([2])
        loss = continuation(z, y)
        self.assertAlmostEqual(float(loss.detach()), float(torch.tensor(7.0).log()), places=5)
        loss.backward()
        self.assertLess(z.grad[0, 2], 0)
        self.assertTrue(all(z.grad[0, k] > 0 for k in EOS))
        z.grad = None
        unlikelihood(z, y).backward()
        self.assertGreater(z.grad[0, 2], 0)

    def test_guard(self):
        import torch
        from interventions import guarded_step

        p = torch.nn.Parameter(torch.tensor(0.0))
        optim = torch.optim.AdamW([p], lr=1.0, weight_decay=0.0)
        p.grad = torch.tensor(-1.0)
        self.assertEqual(guarded_step(optim, [p], lambda: p.square()), 0.0)
        self.assertEqual(p.item(), 0.0)
        self.assertEqual(optim.state[p]["step"].item(), 1.0)


if __name__ == "__main__":
    unittest.main()
