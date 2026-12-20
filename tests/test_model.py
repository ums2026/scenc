import math

import pytest
import torch

from scenc.model import EMB_INIT_STD, build_model, count_parameters
from scenc.tokenizer import CLS, PAD
from scenc.trunk import TrunkConfig

V, L, BINS = 1000, 32, 51
SMALL = TrunkConfig(n_layers=2, d_model=32, n_heads=4, d_ff=64)


def test_parameter_counts_follow_spec():
    """SPEC 3: Arm A's head is tied (no new parameters); Arm B adds a value table and a
    D x n_bins head. Trunks are identical."""
    cfg = TrunkConfig()
    a, b = build_model("A", 18_629, 512, BINS, cfg), build_model("B", 18_629, 512, BINS, cfg)
    ca, cb = count_parameters(a), count_parameters(b)
    d = cfg.d_model
    assert ca["trunk"] == cb["trunk"] == 3_162_624
    assert ca["total"] == 18_629 * d + 512 * d + 2 * d + ca["trunk"]
    assert cb["total"] == 18_629 * d + (BINS + 1) * d + 2 * d + cb["trunk"] + d * BINS


def test_arm_a_head_is_the_embedding_table():
    m = build_model("A", V, L, BINS, SMALL)
    h = torch.randn(5, SMALL.d_model)
    assert torch.equal(m.head(h), h @ m.gene_emb.weight.T)
    assert not any("head" in n for n, _ in m.named_parameters())


def test_embedding_init_and_padding_row():
    for arm in ("A", "B"):
        m = build_model(arm, V, L, BINS, SMALL)
        w = m.gene_emb.weight
        assert torch.all(w[PAD] == 0)
        assert abs(w[1:].std().item() - EMB_INIT_STD) < 0.002


@pytest.mark.parametrize("arm,chance", [("A", math.log(V)), ("B", math.log(BINS))])
def test_initial_loss_near_chance(arm, chance, torch_attention):
    torch.manual_seed(0)
    m = build_model(arm, V, L, BINS, SMALL, attention_cls=torch_attention).eval()
    tokens = torch.randint(3, V, (8, L))
    tokens[:, 0] = CLS
    if arm == "A":
        h, _ = m.encode(tokens)
    else:
        h, _ = m.encode(tokens, torch.randint(1, BINS, (8, L)))
    labels = tokens[:, 1:].reshape(-1) if arm == "A" else torch.randint(1, BINS, (8 * (L - 1),))
    loss = torch.nn.functional.cross_entropy(m.head(h[:, 1:].reshape(-1, SMALL.d_model)), labels)
    assert abs(loss.item() - chance) < 0.5


def test_arm_b_has_no_positional_signal_arm_a_does(torch_attention):
    """ADR 011: permuting Arm B's (gene, value) pairs permutes its outputs; Arm A's depend on order."""
    torch.manual_seed(0)
    genes = torch.randint(3, V, (2, 12))
    values = torch.randint(1, BINS, (2, 12))
    perm = torch.randperm(12)
    b = build_model("B", V, L, BINS, SMALL, attention_cls=torch_attention).eval()
    hb, _ = b.encode(genes, values)
    hb_perm, _ = b.encode(genes[:, perm], values[:, perm])
    torch.testing.assert_close(hb_perm, hb[:, perm])
    a = build_model("A", V, L, BINS, SMALL, attention_cls=torch_attention).eval()
    ha, _ = a.encode(genes)
    ha_perm, _ = a.encode(genes[:, perm])
    assert not torch.allclose(ha_perm, ha[:, perm], atol=1e-4)


@pytest.mark.parametrize("arm", ["A", "B"])
def test_padding_does_not_change_real_positions(arm, torch_attention):
    torch.manual_seed(0)
    m = build_model(arm, V, L, BINS, SMALL, attention_cls=torch_attention).eval()
    g = torch.randint(3, V, (2, 10))
    v = torch.randint(1, BINS, (2, 10))
    gp = torch.cat([g, torch.full((2, 6), PAD)], dim=1)
    vp = torch.cat([v, torch.zeros(2, 6, dtype=torch.long)], dim=1)
    short = m.encode(g)[0] if arm == "A" else m.encode(g, v)[0]
    long = m.encode(gp)[0] if arm == "A" else m.encode(gp, vp)[0]
    torch.testing.assert_close(long[:, :10], short, atol=1e-5, rtol=1e-5)


def test_unknown_arm():
    with pytest.raises(ValueError):
        build_model("C", V, L, BINS, SMALL)
