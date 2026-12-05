"""Random-input forward/backward smoke test for the CAM-DGD model."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from trains.singleTask.distillnets.get_distillation_kernel import (
    DistillationKernel as HeterogeneousKernel,
)
from trains.singleTask.distillnets.get_distillation_kernel_homo import (
    DistillationKernel as HomogeneousKernel,
)
from trains.singleTask.model.CAM_DGD import CAM_DGD


def main():
    torch.manual_seed(7)
    args = SimpleNamespace(
        use_bert=False,
        feature_dims=[768, 74, 35],
        dst_feature_dim_nheads=[30, 6],
        output_dropout=0.1,
    )
    model = CAM_DGD(args)
    node_indices = list(range(4))
    edge_prior = [1.0 / 12] * 12
    kernel_args = dict(
        n_classes=1,
        gd_size=8,
        to_idx=node_indices,
        from_idx=node_indices,
        gd_prior=edge_prior,
        gd_reg=10,
        w_losses=[1, 1],
        metric="l1",
        alpha=1 / 8,
        hyp_params=args,
    )
    homogeneous = HomogeneousKernel(hidden_size=30, **kernel_args)
    heterogeneous = HeterogeneousKernel(hidden_size=60, **kernel_args)
    optimizer = torch.optim.Adam(
        list(model.parameters())
        + list(homogeneous.parameters())
        + list(heterogeneous.parameters()),
        lr=1e-4,
    )

    batch_size, sequence_length, image_size = 2, 50, 64
    text = torch.randn(batch_size, sequence_length, 768)
    audio = torch.randn(batch_size, sequence_length, 74)
    video = torch.randn(batch_size, sequence_length, 35)
    scene = torch.rand(batch_size, sequence_length, image_size, image_size, 3)
    depth = torch.rand(batch_size, sequence_length, image_size, image_size)
    labels = torch.randn(batch_size, 1)

    for step in range(3):
        optimizer.zero_grad()
        output = model(text, audio, video, scene, depth)
        homo_logits = torch.stack([
            output[f"logits_{name}_homo"] for name in model.MODALITIES
        ])
        homo_reprs = torch.stack([
            output[f"repr_{name}_homo"] for name in model.MODALITIES
        ])
        hetero_logits = torch.stack([
            output[f"logits_{name}_hetero"] for name in model.MODALITIES
        ])
        hetero_reprs = torch.stack([
            output[f"repr_{name}_hetero"] for name in model.MODALITIES
        ])
        homo_edges, _ = homogeneous(homo_logits, homo_reprs)
        hetero_edges, _ = heterogeneous(hetero_logits, hetero_reprs)
        homo_losses = homogeneous.distillation_loss(
            homo_logits, homo_reprs, homo_edges
        )
        hetero_losses = heterogeneous.distillation_loss(
            hetero_logits, hetero_reprs, hetero_edges
        )

        loss = F.mse_loss(output["output_logit"], labels)
        loss = loss + sum(homo_losses) + sum(hetero_losses)
        loss = loss + sum(
            F.mse_loss(output[f"recon_{name}"], output[f"origin_{name}"])
            for name in model.MODALITIES
        )
        loss.backward()
        optimizer.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at smoke-test step {step + 1}")
        print(f"step {step + 1}/3: loss={loss.item():.6f}")

    print(f"forward output shape: {tuple(output['output_logit'].shape)}")
    print("backward pass: ok (four modality nodes)")


if __name__ == "__main__":
    main()
