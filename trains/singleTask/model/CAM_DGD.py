"""Four-modality CAM-DGD reference network."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProximityGraphEncoder(nn.Module):
    """Encode depth patches and aggregate neighbors in a spatial proximity graph."""

    def __init__(self, output_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, output_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, depth):
        feature_map = self.encoder(depth)
        batch, channels, height, width = feature_map.shape
        nodes = feature_map.flatten(2).transpose(1, 2)

        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=depth.device, dtype=depth.dtype),
            torch.linspace(-1, 1, width, device=depth.device, dtype=depth.dtype),
            indexing="ij",
        )
        positions = torch.stack((x, y), dim=-1).reshape(-1, 2)
        spatial_distance = torch.cdist(positions, positions)
        depth_values = depth.flatten(2).mean(dim=1)
        if depth_values.shape[1] != nodes.shape[1]:
            depth_values = F.adaptive_avg_pool1d(
                depth_values.unsqueeze(1), nodes.shape[1]
            ).squeeze(1)
        depth_distance = (depth_values.unsqueeze(2) - depth_values.unsqueeze(1)).abs()
        adjacency = torch.exp(-spatial_distance.unsqueeze(0) - depth_distance)
        adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.bmm(adjacency, nodes).mean(dim=1)


class CAM_DGD(nn.Module):
    """Text, audio, video, and image-with-context multimodal model."""

    MODALITIES = ("l", "a", "v", "i")

    def __init__(self, args):
        super().__init__()
        self.use_bert = args.use_bert
        if self.use_bert:
            from ...subNets import BertTextEncoder

            self.text_model = BertTextEncoder(
                use_finetune=args.use_finetune,
                transformers=args.transformers,
                pretrained=args.pretrained,
            )
        feature_dims = tuple(args.feature_dims)
        if len(feature_dims) != 3:
            raise ValueError("feature_dims must contain text, audio, and video sizes")
        self.hidden_dim = int(args.dst_feature_dim_nheads[0])

        self.input_projections = nn.ModuleList([
            nn.Linear(size, self.hidden_dim) for size in feature_dims
        ])
        self.scene_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, self.hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.social_encoder = ProximityGraphEncoder(self.hidden_dim)
        self.scene_ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.GELU()
        )
        self.social_ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.GELU()
        )
        self.context_fusion = nn.Conv1d(
            self.hidden_dim * 2, self.hidden_dim, kernel_size=1
        )

        self.shared_encoder = nn.Sequential(
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=1),
            nn.GELU(),
        )
        self.private_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=1),
                nn.GELU(),
            )
            for _ in self.MODALITIES
        ])
        self.decoders = nn.ModuleList([
            nn.Conv1d(self.hidden_dim * 2, self.hidden_dim, kernel_size=1)
            for _ in self.MODALITIES
        ])
        head_count = int(args.dst_feature_dim_nheads[1])
        while self.hidden_dim % head_count:
            head_count -= 1
        self.individual_attention = nn.ModuleList([
            nn.MultiheadAttention(self.hidden_dim, head_count, batch_first=True)
            for _ in self.MODALITIES
        ])
        self.cross_attention = nn.ModuleList([
            nn.MultiheadAttention(self.hidden_dim, head_count, batch_first=True)
            for _ in self.MODALITIES
        ])
        self.modality_gates = nn.ModuleList([
            nn.Linear(self.hidden_dim * 2, self.hidden_dim)
            for _ in self.MODALITIES
        ])
        self.homo_classifiers = nn.ModuleList([
            nn.Linear(self.hidden_dim, 1) for _ in self.MODALITIES
        ])
        self.hetero_classifiers = nn.ModuleList([
            nn.Linear(self.hidden_dim * 2, 1) for _ in self.MODALITIES
        ])
        self.context_classifier = nn.Linear(self.hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dim * len(self.MODALITIES), self.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(float(args.output_dropout)),
            nn.Linear(self.hidden_dim * 2, 1),
        )

    @staticmethod
    def _time_mean(features):
        return features.mean(dim=1)

    def _encode_context(self, context_frames, depth_maps, batch_size, sequence_length,
                        reference):
        if context_frames is None or depth_maps is None:
            raise ValueError("context_frames and depth_maps are required for modality I")
        if context_frames.ndim != 5 or depth_maps.ndim != 4:
            raise ValueError(
                "Expected context_frames (B,T,3,H,W) and depth_maps (B,T,H,W)"
            )
        if context_frames.shape[:2] != (batch_size, sequence_length):
            raise ValueError("Context sequence dimensions must match video features")
        if depth_maps.shape[:2] != (batch_size, sequence_length):
            raise ValueError("Depth sequence dimensions must match video features")
        frames = context_frames.reshape(-1, *context_frames.shape[2:]).to(
            device=reference.device, dtype=reference.dtype
        )
        if frames.shape[1] != 3 and frames.shape[-1] == 3:
            frames = frames.permute(0, 3, 1, 2).contiguous()
        depth = depth_maps.reshape(-1, 1, *depth_maps.shape[2:]).to(
            device=reference.device, dtype=reference.dtype
        )
        scene = self.scene_encoder(frames)
        social = self.social_encoder(depth)
        scene = self.scene_ffn(scene)
        social = self.social_ffn(social)
        context = self.context_fusion(
            torch.cat((scene, social), dim=-1).view(
                batch_size, sequence_length, -1
            ).transpose(1, 2)
        ).transpose(1, 2)
        return context * reference

    def forward(self, text, audio, video, context_frames=None, depth_maps=None,
                is_distill=False):
        if self.use_bert:
            text = self.text_model(text)
        inputs = (text, audio, video)
        projected = [
            projection(value)
            for projection, value in zip(self.input_projections, inputs)
        ]
        context = self._encode_context(
            context_frames, depth_maps, video.shape[0], video.shape[1], projected[2]
        )
        originals = [value.transpose(1, 2) for value in projected] + [
            context.transpose(1, 2)
        ]

        shared, private, reconstructions = [], [], []
        for index, original in enumerate(originals):
            shared_feature = self.shared_encoder(original)
            private_feature = self.private_encoders[index](original)
            shared.append(shared_feature.transpose(1, 2))
            private.append(private_feature.transpose(1, 2))
            reconstructions.append(self.decoders[index](
                torch.cat((shared_feature, private_feature), dim=1)
            ))

        attended, hetero, gated = [], [], []
        for index in range(len(self.MODALITIES)):
            individual, _ = self.individual_attention[index](
                shared[index] + private[index],
                shared[index] + private[index],
                shared[index] + private[index],
                need_weights=False,
            )
            other_modalities = [
                shared[j] + private[j] for j in range(len(self.MODALITIES))
                if j != index
            ]
            cross_context = torch.cat(other_modalities, dim=1)
            cross, _ = self.cross_attention[index](
                individual, cross_context, cross_context, need_weights=False
            )
            attended.append(individual + cross)
            shared_mean = self._time_mean(shared[index])
            private_mean = self._time_mean(private[index])
            gate = torch.sigmoid(self.modality_gates[index](
                torch.cat((shared_mean, private_mean), dim=-1)
            ))
            gated.append(gate * shared_mean + (1.0 - gate) * private_mean)
            hetero.append(torch.cat((
                self._time_mean(attended[-1]),
                private_mean,
            ), dim=-1))

        homo_repr = [self._time_mean(feature) for feature in shared]
        hetero_repr = hetero
        homo_logits = [
            classifier(feature) for classifier, feature
            in zip(self.homo_classifiers, homo_repr)
        ]
        hetero_logits = [
            classifier(feature) for classifier, feature
            in zip(self.hetero_classifiers, hetero_repr)
        ]
        context_logits = self.context_classifier(gated[3])
        output = self.classifier(torch.cat(gated, dim=-1))

        result = {
            "output_logit": output,
            "logits_c": context_logits,
            "origin_l": originals[0],
            "origin_a": originals[1],
            "origin_v": originals[2],
            "origin_i": originals[3],
        }
        for index, name in enumerate(self.MODALITIES):
            result[f"s_{name}"] = shared[index]
            result[f"c_{name}"] = private[index]
            result[f"recon_{name}"] = reconstructions[index]
            result[f"s_{name}_r"] = self.shared_encoder(
                reconstructions[index]
            )
            result[f"logits_{name}_homo"] = homo_logits[index]
            result[f"repr_{name}_homo"] = homo_repr[index]
            result[f"logits_{name}_hetero"] = hetero_logits[index]
            result[f"repr_{name}_hetero"] = hetero_repr[index]
            result[f"last_h_{name}"] = attended[index]
            result[f"proj_s_{name}"] = homo_repr[index]
            result[f"{name}_sim"] = homo_repr[index]
            result[f"c_{name}_sim"] = homo_repr[index]
        return result
