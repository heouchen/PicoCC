"""Self-anchoring 4-level SpatialLocusMiniCCMNet (~111K params at width=24).

Replaces external 942K CCMNet teachers with a compact zero-external-teacher F*N + B
anchor receiving direct 64x64 physical Planckian locus maps and CameraLocusEncoder embeddings.
"""

import torch
import torch.fft as fft
import torch.nn as nn
import torch.nn.functional as F

from colornet import ops
from colornet.models.ccmnet import load_native_modules
from colornet.models.tinyunet import CameraLocusEncoder


class SpatialLocusMiniCCMNet(nn.Module):
    """Compact 4-level F*N+B self-anchor with direct 64x64 physical Planckian locus channels."""

    def __init__(self, *, width: int = 24, device: str = "cuda:0"):
        super().__init__()
        native = load_native_modules()
        base_net = native.network(device=device, max_conv_depth=width)
        layers_mod = native.network.__init__.__globals__
        Encoder = layers_mod["Encoder"]
        Decoder = layers_mod["Decoder"]
        DoubleConvBlock = layers_mod["DoubleConvBlock"]

        self.input_size = 64
        self.device = device
        self.u_coord, self.v_coord = ops.get_uv_coord(64, tensor=True, device=device)
        self.softmax = nn.Softmax(dim=-1)
        self.histogram_layer = base_net.histogram_layer
        self._get_illum_hist = base_net.get_illum_hist
        self.cam_mlp = CameraLocusEncoder(embed_dim=8).to(device)

        # 4 (2 hist + 2 uv) + 2 (raw + smoothed 64x64 Planckian locus) + 8 (global camera MLP)
        in_ch = 4 + 2 + 8
        first_ch = min(2 * in_ch, width)
        self.encoder = Encoder(
            in_channel=in_ch,
            first_conv_depth=first_ch,
            max_conv_depth=width,
            data_num=1,
            depth=4,
            normalization=True,
            norm_type="BN",
        ).to(device)
        enc_out = min(first_ch * (2**3), width)
        self.bottleneck = DoubleConvBlock(
            in_depth=enc_out,
            mid_depth=min(first_ch * (2**4), width),
            out_depth=enc_out,
            pooling=False,
            normalization_block="Second",
            normalization=False,
            norm_type="IN",
        ).to(device)
        self.decoder_FB = Decoder(
            output_channels=3,
            encoder_first_conv_depth=first_ch,
            encoder_max_conv_depth=width,
            normalization=True,
            norm_type="IN",
            depth=4,
        ).to(device)

    @staticmethod
    def _smooth_map(x: torch.Tensor) -> torch.Tensor:
        for _ in range(3):
            x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        return x / x.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)

    def forward(self, N, model_in_N, cm1, cm2):
        b = N.shape[0]
        ih = self._get_illum_hist(cm1.reshape(b, 3, 3), cm2.reshape(b, 3, 3)).unsqueeze(1)
        ih_s = self._smooth_map(ih)
        loc_2d = torch.cat((ih, ih_s), dim=1).unsqueeze(1)
        cfe = self.cam_mlp(cm1, cm2).unsqueeze(1).unsqueeze(-1).unsqueeze(-1).expand(-1, 1, -1, 64, 64)
        x = torch.cat([model_in_N, loc_2d, cfe], dim=2)
        lat, eo = self.encoder(x)
        lat = self.bottleneck(lat)
        fb = self.decoder_FB(lat, eo)
        F_out = fb[:, :2]
        B_out = fb[:, 2]
        N_h = N[:, :2]
        conv = fft.irfft2(fft.rfft2(N_h.float()) * fft.rfft2(F_out.float()), s=(64, 64)).sum(dim=1)
        logits = torch.clamp(conv + B_out.float(), -100, 100)
        P = self.softmax(logits.reshape(b, -1)).reshape_as(logits)
        u = (P * self.u_coord).sum(dim=(-1, -2))
        v = (P * self.v_coord).sum(dim=(-1, -2))
        u, v = ops.from_coord_to_uv(64, u, v)
        rgb = ops.uv_to_rgb(torch.stack((u, v), dim=1), tensor=True)
        return rgb, P, F_out, B_out, logits
