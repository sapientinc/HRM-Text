"""Compare cached HRM inference to a model configured at the requested depth.

Run on a FlashAttention-3 GPU with python -m scripts.test_hrm_inference_depth.
"""
import torch

from models.baselines.hrm_nocarry_bp_warmup import HierarchicalReasoningModel


@torch.inference_mode()
def main():
    config = dict(max_seq_len=16, n_layers=1, hidden_size=128, num_heads=2,
                  expansion=2, init_type="lecun_normal", norm_type="pre", norm_eps=1e-5,
                  pos_emb_type="rope", rope_theta=10000, H_cycles=2, L_cycles=3)
    model = HierarchicalReasoningModel(config).to(device="cuda", dtype=torch.bfloat16).eval()
    cache_kwargs = dict(max_batch_size=1, max_seq_len=16, dtype=torch.bfloat16, device="cuda")

    for invalid in (0, -1, 1.5, True):
        try:
            model.create_cache(h_cycles=invalid, **cache_kwargs)
        except ValueError:
            continue
        raise AssertionError(f"Accepted invalid h_cycles={invalid!r}")

    for depth in (1, 3, None):
        expected = config["H_cycles"] if depth is None else depth
        reference = HierarchicalReasoningModel(dict(config, H_cycles=expected)).to(
            device="cuda", dtype=torch.bfloat16
        ).eval()
        reference.load_state_dict(model.state_dict())

        cache = model.create_cache(h_cycles=depth, **cache_kwargs)
        baseline = reference.create_cache(**cache_kwargs)
        assert len(cache["H"]) == expected
        assert len(cache["L"]) == expected * config["L_cycles"]
        assert model.H_cycles == config["H_cycles"]

        for start, length in ((0, 5), (5, 1), (6, 1)):
            x = torch.randn(1, length, 128, device="cuda", dtype=torch.bfloat16)
            positions = torch.arange(start, start + length, device="cuda")
            kwargs = dict(cache_lengths=start, position_ids=positions)
            _, actual = model(None, x, cache=cache, **kwargs)
            _, wanted = reference(None, x, cache=baseline, **kwargs)
            torch.testing.assert_close(actual, wanted)


if __name__ == "__main__":
    main()
