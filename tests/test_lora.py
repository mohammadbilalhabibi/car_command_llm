"""The own LoRA layer (needs PyTorch; without it these tests are skipped)."""

import json

import pytest

torch = pytest.importorskip("torch")

from car_llm.lm import add_lora, left_padded, load_adapter, save_adapter, shrink_outputs  # noqa: E402
from car_llm.train import batches, pieces, rate, update  # noqa: E402


class Block(torch.nn.Module):
    """Two layers with the names of the real model and one that must not be touched."""

    def __init__(self):
        super().__init__()
        self.q_proj, self.other = torch.nn.Linear(6, 6, bias=False), torch.nn.Linear(6, 6)
        self.output_linear = torch.nn.Linear(6, 4, bias=False)

    def forward(self, x):
        return self.output_linear(torch.relu(self.other(self.q_proj(x))))


def model():
    torch.manual_seed(0)
    return torch.nn.ModuleDict({"layer": Block()})


def test_untrained_lora_changes_nothing_and_only_lora_is_trainable():
    x, plain, changed = torch.randn(3, 6), model(), model()
    layers = add_lora(changed, rank=2, alpha=4)
    assert sorted(layers) == ["layer.output_linear", "layer.q_proj"]
    assert torch.equal(plain["layer"](x), changed["layer"](x))
    assert all(("lora_" in name) == p.requires_grad for name, p in changed.named_parameters())


def trained():
    changed = model()
    layers = add_lora(changed, rank=2, alpha=4)
    with torch.no_grad():
        for layer in layers.values():
            layer.lora_B.normal_()
    return changed, layers


def test_merged_weights_give_the_same_output():
    changed, layers = trained()
    x = torch.randn(3, 6)
    for layer in layers.values():
        assert torch.allclose(layer(x), x @ layer.merged().T, atol=1e-5)


def test_adapter_survives_saving(tmp_path):
    changed, layers = trained()
    save_adapter(tmp_path, layers, 2, 4)
    names = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
    assert (names["r"], names["lora_alpha"]) == (2, 4)
    again, x = model(), torch.randn(3, 6)
    load_adapter(again, tmp_path)
    assert torch.allclose(again["layer"](x), changed["layer"](x), atol=1e-2)       # saved as 16-bit numbers


class FeedForward(torch.nn.Module):
    """The feed-forward part of the real model: one half of the values opens or closes the other half."""

    def __init__(self):
        super().__init__()
        self.activation = torch.nn.SiLU()
        self.input_linear = torch.nn.Linear(6, 16, bias=False)
        self.output_linear = torch.nn.Linear(8, 6, bias=False)

    def forward(self, x):
        gate, value = self.input_linear(x).chunk(2, dim=-1)
        return self.output_linear(self.activation(gate) * value)


class Layer(torch.nn.Module):
    """A layer with the residual connections and the names of the real model."""

    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.ModuleDict({"o_proj": torch.nn.Linear(6, 6, bias=False)})
        self.self_attn.__dict__.update(self.self_attn._modules)                  # makes layer.self_attn.o_proj work
        self.shared_mlp = FeedForward()
        self.residual_multiplier = 0.263

    def forward(self, x):
        x = x + self.self_attn["o_proj"](x) * self.residual_multiplier
        return x + self.shared_mlp(x) * self.residual_multiplier


def test_shrinking_the_outputs_changes_nothing_but_the_size_of_the_numbers():
    torch.manual_seed(3)
    plain, x = Layer(), torch.randn(5, 6)
    small = Layer()
    small.load_state_dict(plain.state_dict())
    model = torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"layers": torch.nn.ModuleList([small])})})
    shrink_outputs(model.requires_grad_(False))
    assert small.residual_multiplier == 1.0
    assert torch.allclose(plain(x), small(x), atol=1e-6)
    sizes = []
    for layer in (plain, small):
        layer.shared_mlp.output_linear.register_forward_pre_hook(lambda module, given: sizes.append(given[0].abs().max().item()))
        layer(x)
    assert sizes[1] == pytest.approx(sizes[0] / 16, rel=1e-4)
    with torch.no_grad():
        for name, layer in add_lora(small, 2, 4).items():
            torch.nn.init.normal_(layer.lora_B)
            original = plain.get_submodule(name)
            original.weight += 2 * layer.lora_B @ layer.lora_A                    # alpha / rank = 2, in the original scale
            assert torch.allclose(layer.merged(), original.weight, atol=1e-4)
    assert torch.allclose(small(x), plain(x), rtol=1e-3, atol=1e-3)


def test_a_step_without_any_usable_part_is_skipped():
    """If the only part of a step is too large for 16-bit numbers, there is no gradient; the next step must work again."""
    number = torch.nn.Parameter(torch.ones(2))
    optimizer, scaler = torch.optim.AdamW([number], lr=0.1), torch.amp.GradScaler("cpu", init_scale=8.0)
    for usable in (False, True, False, True):
        before = number.detach().clone()
        if usable:
            scaler.scale(number.sum()).backward()
        assert update([number], optimizer, scaler) is usable
        assert torch.equal(before, number.detach()) is not usable
        assert number.grad is None


def test_left_padding():
    ids, mask = left_padded([[1, 2, 3], [4]], pad=0, device="cpu")
    assert ids.tolist() == [[1, 2, 3], [0, 0, 4]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_batches_contain_everything_once_and_have_similar_lengths():
    lengths = [n % 37 for n in range(1000)]
    groups = batches(lengths, 4, seed=1)
    assert sorted(n for g in groups for n in g) == list(range(1000))
    assert sum(max(lengths[n] for n in g) - min(lengths[n] for n in g) for g in groups) / len(groups) < 3
    assert groups == batches(lengths, 4, seed=1) != batches(lengths, 4, seed=2)


def test_pieces_respect_the_token_budget():
    lengths = [10, 12, 30, 31, 90, 500]
    parts = pieces([0, 1, 2, 3, 4, 5], lengths, budget=100)
    assert parts == [[0, 1, 2], [3], [4], [5]]                # 3 x 30 tokens fit; one very long sentence still gets its turn
    assert sum(parts, []) == [0, 1, 2, 3, 4, 5]


def test_learning_rate_rises_and_falls():
    values = [rate(step, 100, 1.0, 10) for step in range(100)]
    assert values[0] == pytest.approx(0.1)
    assert max(values) == pytest.approx(1.0)
    assert values[-1] < 0.11
