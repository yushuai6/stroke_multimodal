# model.py

import torch
import torch.nn as nn
import config


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ModalityEncoder(nn.Module):
    """Modality-specific 3D CNN encoder."""

    def __init__(self, base):
        super().__init__()

        self.stage1 = ConvBlock(1, base)
        self.pool1 = nn.MaxPool3d(2)

        self.stage2 = ConvBlock(base, base * 2)
        self.pool2 = nn.MaxPool3d(2)

        self.stage3 = ConvBlock(base * 2, base * 4)
        self.pool3 = nn.MaxPool3d(2)

        self.stage4 = ConvBlock(base * 4, base * 8)

        self.dropout = nn.Dropout3d(config.CNN_DROPOUT)

    def forward(self, x):
        x = self.stage1(x)
        x = self.pool1(x)

        x = self.stage2(x)
        x = self.pool2(x)

        x = self.stage3(x)
        x = self.pool3(x)

        x = self.stage4(x)
        x = self.dropout(x)

        return x


class CNNTransformerHybrid(nn.Module):
    """Modality-aware 3D CNN-Transformer with ordinal supervision."""

    def __init__(self):
        super().__init__()

        self.modality_names = list(config.MODALITIES)
        self.num_modalities = len(self.modality_names)

        if config.IN_CHANNELS != self.num_modalities:
            raise ValueError(
                f"config.IN_CHANNELS={config.IN_CHANNELS}, but "
                f"len(config.MODALITIES)={self.num_modalities}."
            )

        self.adc_idx = self._get_modality_index("MR_ADC")
        self.dwi_idx = self._get_modality_index("MR_DWI")

        base = config.CNN_BASE_CHANNELS
        self.feature_channels = base * 8
        self.embed_dim = config.TRANSFORMER_DIM

        self.modality_encoders = nn.ModuleList([
            ModalityEncoder(base)
            for _ in range(self.num_modalities)
        ])

        # DWI/ADC-guided feature enhancement
        self.guided_spatial_gate = nn.Sequential(
            nn.Conv3d(
                self.feature_channels * 2,
                self.feature_channels,
                kernel_size=1,
            ),
            nn.BatchNorm3d(self.feature_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                self.feature_channels,
                self.feature_channels,
                kernel_size=1,
            ),
            nn.Sigmoid(),
        )

        self.global_pool = nn.AdaptiveAvgPool3d(1)

        # Patient-specific modality scoring
        self.modality_score = nn.Sequential(
            nn.Linear(
                self.feature_channels * 2,
                self.feature_channels,
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(config.TRANSFORMER_DROPOUT),
            nn.Linear(self.feature_channels, 1),
        )

        self.last_modality_weights = None

        self.proj = nn.Linear(
            self.feature_channels,
            self.embed_dim,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=config.TRANSFORMER_HEADS,
            dim_feedforward=int(
                self.embed_dim * config.TRANSFORMER_MLP_RATIO
            ),
            dropout=config.TRANSFORMER_DROPOUT,
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.TRANSFORMER_DEPTH,
        )

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, self.embed_dim)
        )

        self.norm = nn.LayerNorm(self.embed_dim)

        self.head = nn.Linear(
            self.embed_dim,
            1,
        )

        self.ordinal_head = nn.Linear(
            self.embed_dim,
            config.ORDINAL_NUM_THRESHOLDS,
        )

        self._init_weights()

    def _get_modality_index(self, modality_name):
        if modality_name not in self.modality_names:
            raise ValueError(
                f"Required modality '{modality_name}' not found in "
                f"config.MODALITIES: {self.modality_names}"
            )

        return self.modality_names.index(modality_name)

    def _init_weights(self):
        nn.init.trunc_normal_(
            self.cls_token,
            std=0.02,
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(
                    m.weight,
                    std=0.02,
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(
                    m.weight,
                    nonlinearity="relu",
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(
                m,
                (nn.BatchNorm3d, nn.LayerNorm),
            ):
                if m.weight is not None:
                    nn.init.ones_(m.weight)

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _encode_modalities(self, x):
        features = []

        for i, encoder in enumerate(self.modality_encoders):
            xi = x[:, i:i + 1]
            features.append(encoder(xi))

        return features

    def _apply_dwi_adc_guidance(self, features):
        adc_feat = features[self.adc_idx]
        dwi_feat = features[self.dwi_idx]

        acute_feat = 0.5 * (
            adc_feat + dwi_feat
        )

        guided_features = []

        for feat in features:
            gate_input = torch.cat(
                [feat, acute_feat],
                dim=1,
            )

            gate = self.guided_spatial_gate(
                gate_input
            )

            guided_feat = feat * (
                1.0 + gate
            )

            guided_features.append(
                guided_feat
            )

        return guided_features, acute_feat

    def _modality_attention_fusion(
        self,
        guided_features,
        acute_feat,
    ):
        B = guided_features[0].shape[0]

        modality_vectors = []

        for feat in guided_features:
            vector = self.global_pool(
                feat
            ).flatten(1)

            modality_vectors.append(
                vector
            )

        modality_vectors = torch.stack(
            modality_vectors,
            dim=1,
        )

        acute_vector = self.global_pool(
            acute_feat
        ).flatten(1)

        acute_vector = acute_vector.unsqueeze(
            1
        ).expand(
            -1,
            self.num_modalities,
            -1,
        )

        score_input = torch.cat(
            [modality_vectors, acute_vector],
            dim=-1,
        )

        modality_scores = self.modality_score(
            score_input
        ).squeeze(-1)

        modality_weights = torch.softmax(
            modality_scores,
            dim=1,
        )

        self.last_modality_weights = (
            modality_weights.detach()
        )

        fused = 0.0

        for i, feat in enumerate(
            guided_features
        ):
            weight = modality_weights[
                :, i
            ].view(
                B, 1, 1, 1, 1
            )

            fused = fused + weight * feat

        return fused

    def forward(
        self,
        x,
        return_ordinal=False,
    ):
        features = self._encode_modalities(
            x
        )

        guided_features, acute_feat = (
            self._apply_dwi_adc_guidance(
                features
            )
        )

        x = self._modality_attention_fusion(
            guided_features,
            acute_feat,
        )

        B, C, Z, Y, X = x.shape

        # Convert 3D feature map to spatial tokens
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)

        cls = self.cls_token.expand(
            B,
            -1,
            -1,
        )

        x = torch.cat(
            [cls, x],
            dim=1,
        )

        x = self.transformer(x)
        x = self.norm(x[:, 0])

        binary_logits = self.head(x)
        binary_logits = torch.clamp(
            binary_logits,
            -20,
            20,
        )

        if not return_ordinal:
            return binary_logits

        ordinal_logits = self.ordinal_head(x)
        ordinal_logits = torch.clamp(
            ordinal_logits,
            -20,
            20,
        )

        return binary_logits, ordinal_logits