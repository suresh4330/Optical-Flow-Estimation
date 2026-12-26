"""Pure-PyTorch PWC-Net architecture compatible with `sniklaus/pytorch-pwc` weights.

Architecture follows Sun et al. (CVPR 2018), "PWC-Net: CNNs for Optical Flow Using
Pyramid, Warping, and Cost Volume", using pure-PyTorch local cost volume correlation
(`flowbench.ops.correlation.compute_cost_volume`) so it runs identically on CPU and CUDA
without fragile CuPy/C++ extensions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from flowbench.ops.correlation import compute_cost_volume
from flowbench.ops.warping import backward_warp_torch


class _Extractor(nn.Module):
    """Six-level convolutional feature pyramid extractor (channels: 16..196)."""

    def __init__(self) -> None:
        super().__init__()
        self.netOne = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netTwo = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netThr = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netFou = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netFiv = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netSix = nn.Sequential(
            nn.Conv2d(128, 196, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(196, 196, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(196, 196, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )

    def forward(self, ten_input: torch.Tensor) -> list[torch.Tensor]:
        ten_one = self.netOne(ten_input)
        ten_two = self.netTwo(ten_one)
        ten_thr = self.netThr(ten_two)
        ten_fou = self.netFou(ten_thr)
        ten_fiv = self.netFiv(ten_fou)
        ten_six = self.netSix(ten_fiv)
        return [ten_one, ten_two, ten_thr, ten_fou, ten_fiv, ten_six]


class _Decoder(nn.Module):
    """DenseNet-style optical flow decoder operating at one pyramid level."""

    def __init__(self, int_level: int, max_displacement: int = 4) -> None:
        super().__init__()
        self.int_level = int_level
        self.max_displacement = max_displacement
        corr_ch = (2 * max_displacement + 1) ** 2  # 81 for md=4

        level_channels = [
            None,
            None,
            corr_ch + 32 + 2 + 2,
            corr_ch + 64 + 2 + 2,
            corr_ch + 96 + 2 + 2,
            corr_ch + 128 + 2 + 2,
            corr_ch,
        ]
        int_current = level_channels[int_level]
        assert int_current is not None

        if int_level < 6:
            int_previous = level_channels[int_level + 1]
            assert int_previous is not None
            self.netUpflow = nn.ConvTranspose2d(2, 2, kernel_size=4, stride=2, padding=1)
            self.netUpfeat = nn.ConvTranspose2d(
                int_previous + 128 + 128 + 96 + 64 + 32,
                2,
                kernel_size=4,
                stride=2,
                padding=1,
            )
            self.fltBackwarp: float | None = [None, None, 5.0, 2.5, 1.25, 0.625, None][int_level]
        else:
            self.fltBackwarp = None

        self.netOne = nn.Sequential(
            nn.Conv2d(int_current, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netTwo = nn.Sequential(
            nn.Conv2d(int_current + 128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netThr = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netFou = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128 + 96, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netFiv = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128 + 96 + 64, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.netSix = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128 + 96 + 64 + 32, 2, kernel_size=3, stride=1, padding=1),
        )

    def forward(
        self,
        ten_one: torch.Tensor,
        ten_two: torch.Tensor,
        obj_previous: dict[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor]:
        if obj_previous is None:
            ten_volume = F.leaky_relu(
                compute_cost_volume(
                    ten_one, ten_two, max_displacement=self.max_displacement, reduction="mean"
                ),
                negative_slope=0.1,
                inplace=False,
            )
            ten_feat = ten_volume
        else:
            assert self.fltBackwarp is not None
            ten_flow = self.netUpflow(obj_previous["tenFlow"])
            ten_upfeat = self.netUpfeat(obj_previous["tenFeat"])
            warped_two, _ = backward_warp_torch(
                ten_two,
                ten_flow * self.fltBackwarp,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            ten_volume = F.leaky_relu(
                compute_cost_volume(
                    ten_one, warped_two, max_displacement=self.max_displacement, reduction="mean"
                ),
                negative_slope=0.1,
                inplace=False,
            )
            ten_feat = torch.cat([ten_volume, ten_one, ten_flow, ten_upfeat], dim=1)

        ten_feat = torch.cat([self.netOne(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netTwo(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netThr(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netFou(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.netFiv(ten_feat), ten_feat], dim=1)
        ten_flow_out = self.netSix(ten_feat)
        return {"tenFlow": ten_flow_out, "tenFeat": ten_feat}


class _Refiner(nn.Module):
    """Dilated context network refining the level-2 optical flow estimate."""

    def __init__(self, max_displacement: int = 4) -> None:
        super().__init__()
        corr_ch = (2 * max_displacement + 1) ** 2
        in_ch = corr_ch + 32 + 2 + 2 + 128 + 128 + 96 + 64 + 32  # 565 for md=4
        self.netMain = nn.Sequential(
            nn.Conv2d(in_ch, 128, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=4, dilation=4),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 96, kernel_size=3, stride=1, padding=8, dilation=8),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(96, 64, kernel_size=3, stride=1, padding=16, dilation=16),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(32, 2, kernel_size=3, stride=1, padding=1, dilation=1),
        )

    def forward(self, ten_input: torch.Tensor) -> torch.Tensor:
        return self.netMain(ten_input)


class PWCNet(nn.Module):
    """Pure-PyTorch PWC-Net returning full-resolution flow tensor `(B, 2, H, W)`."""

    def __init__(self, max_displacement: int = 4, output_flow_scale: float = 20.0) -> None:
        super().__init__()
        self.output_flow_scale = float(output_flow_scale)
        self.netExtractor = _Extractor()
        self.netTwo = _Decoder(2, max_displacement=max_displacement)
        self.netThr = _Decoder(3, max_displacement=max_displacement)
        self.netFou = _Decoder(4, max_displacement=max_displacement)
        self.netFiv = _Decoder(5, max_displacement=max_displacement)
        self.netSix = _Decoder(6, max_displacement=max_displacement)
        self.netRefiner = _Refiner(max_displacement=max_displacement)

    def forward(self, ten_one: torch.Tensor, ten_two: torch.Tensor) -> torch.Tensor:
        """Estimate optical flow from `ten_one` to `ten_two` (BGR `[0, 1]`, H & W % 64 == 0)."""
        feats_one = self.netExtractor(ten_one)
        feats_two = self.netExtractor(ten_two)

        est = self.netSix(feats_one[-1], feats_two[-1], None)
        est = self.netFiv(feats_one[-2], feats_two[-2], est)
        est = self.netFou(feats_one[-3], feats_two[-3], est)
        est = self.netThr(feats_one[-4], feats_two[-4], est)
        est = self.netTwo(feats_one[-5], feats_two[-5], est)

        quarter_flow = est["tenFlow"] + self.netRefiner(est["tenFeat"])
        full_flow = F.interpolate(
            input=quarter_flow,
            size=(ten_one.shape[2], ten_one.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        return full_flow * self.output_flow_scale
