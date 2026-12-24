"""Construct each complete model before optimization. Import this module when loading its checkpoints."""
from pathlib import Path
import torch
from ultralytics.nn.extra_modules.block import FGM, OmniKernel, C2f_RCB
from ultralytics.nn.modules.block import BasicBlock
from profile_table5_complexity import build_variants, RTDETRDetectionModel

GATES = ('no_fft', 'spatial', 'plain_fft', 'matched', 'radial')
WIDTHS = {'narrow': (64, 128, 256, 512), 'wide': (128, 256, 384, 384)}
VARIANTS = GATES + tuple(f'{b}_{w}' for w in WIDTHS for b in ('basic', 'rxfa'))


class Spatial(FGM):

    def forward(self, x):
        a, b = self.dwconv1(x), self.dwconv2(x)
        return (a * b).abs() * self.alpha + x * self.beta


class DirectKernel(OmniKernel):
    """Evaluate frequency-independent channel scaling directly and use a spatial product."""

    def forward(self, x):
        out = self.in_conv(x)
        # |IFFT(a_c FFT(out))| = |a_c out| for a channel-constant, real gain a_c.
        fca = (self.fac_conv(self.fac_pool(out)) * out).abs()
        sca = self.conv(self.pool(fca)) * fca
        global_out = self.fgm(sca)
        large, local = self.large_branch(out), self.dw_11(out)
        edge = self.visdrone_detector(out)
        w = self.base_weights.softmax(dim=0)
        z = x + w[0] * (1 + edge) * large + w[1] * local + w[2] * global_out
        return self.out_conv(self.act(z))


class PlainFFT(FGM):
    """Eq. 17 with the extra frequency weight removed."""

    def forward(self, x):
        a, b = self.dwconv1(x), self.dwconv2(x)
        product = a * torch.fft.fft2(b, norm='backward')
        return torch.fft.ifft2(product, norm='backward').abs() * self.alpha + x * self.beta


def matched_selection(h, w):
    """Permute the full-model selection within conjugate pairs of bins on a fixed grid."""
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    ref = ((torch.fft.fftfreq(h)[:, None]**2 + torch.fft.fftfreq(w)[None, :]**2).sqrt() > .3).flatten()
    flat = (y * w + x).flatten()
    neg = ((-y % h) * w + (-x % w)).flatten()
    representatives = flat[flat < neg]
    order = torch.randperm(len(representatives), generator=torch.Generator().manual_seed(4759643))
    mask = ref.clone()
    mask[representatives] = ref[representatives[order]]
    mask[neg[representatives]] = mask[representatives]
    assert mask.sum() == ref.sum() and torch.equal(mask, mask[neg]) and not mask[0]
    return mask.float().reshape(1, 1, h, w)


class Matched(FGM):
    """Same active count as Eq. 17, without sorting the bins by frequency."""

    def forward(self, x):
        a, b = self.dwconv1(x), self.dwconv2(x)
        h, w = b.shape[-2:]
        sel = getattr(self, '_selection', None)
        if sel is None or sel.shape[-2:] != (h, w) or sel.device != x.device:
            self._selection = sel = matched_selection(h, w).to(device=x.device)
        z = torch.fft.fft2(b, norm='backward') * (1 + self.high_freq_boost * sel)
        return torch.fft.ifft2(a * z, norm='backward').abs() * self.alpha + x * self.beta


S6 = {'A': 'basic_narrow', 'B': 'rxfa_narrow', 'C': 'basic_wide', 'D': 'rxfa_wide'}


def stage_indices(name):
    return (4, 5, 6, 7) if name in (S6['A'], S6['B']) else (2, 4, 6, 8)


class TransitionRXFA(torch.nn.Module):
    """B, stages S3-S5. Reuse both stride-two paths from the corresponding R18 stage."""

    def __init__(self, first, width):
        super().__init__()
        assert first.branch2a.conv.stride == (2, 2) and not first.shortcut
        self.down = first.branch2a
        self.short = first.short
        self.rxfa = C2f_RCB(width, width, n=2)
        self.act = first.act

    def forward(self, x):
        return self.act(self.rxfa(self.down(x)) + self.short(x))


def replace_stage(net, i, layer):
    old = net.model[i]
    layer.i, layer.f, layer.type = old.i, old.f, type(layer).__name__
    layer.np = sum(p.numel() for p in layer.parameters())
    net.model[i] = layer


def construct(name):
    """Same seed and common initialization for the four S5 configurations, no weight transfer."""
    if name not in VARIANTS:
        raise ValueError(name)
    gate = name in GATES
    # Construct each pair from the same Table 5 model before changing its stages.
    cfg = build_variants()[7 if gate else (0 if name.endswith('_narrow') else 1)][-1]
    model = RTDETRDetectionModel(cfg, nc=10, verbose=False)
    if gate:
        modules = [m for m in model.modules() if type(m) is FGM]
        assert len(modules) == 1
        g = modules[0]
        if name == 'no_fft':
            assert type(model.model[20].m) is OmniKernel
            model.model[20].m.__class__ = DirectKernel
        if name in ('spatial', 'no_fft', 'plain_fft'):
            del g.high_freq_boost
            g.__class__ = PlainFFT if name == 'plain_fft' else Spatial
        if name == 'matched':
            g.__class__ = Matched
        model.model[20].np = sum(p.numel() for p in model.model[20].parameters())
    elif name == S6['B']:
        for i, c in zip(stage_indices(name), WIDTHS['narrow']):
            layer = C2f_RCB(c, c, n=2) if i == 4 else TransitionRXFA(model.model[i].blocks[0], c)
            replace_stage(model, i, layer)
    elif name == S6['C']:
        for i, c, n in zip(stage_indices(name), WIDTHS['wide'], (1, 1, 1, 3)):
            assert len(model.model[i].m) == n
            replace_stage(model, i, torch.nn.Sequential(*(BasicBlock(c, c, 1, True) for _ in range(n))))
    model.ablation_variant = name
    return model


def verify(model, name):
    assert model.ablation_variant == name
    if name in GATES:
        gates = [m for m in model.modules() if isinstance(m, FGM)]
        assert len(gates) == 1 and type(gates[0]) is dict(
            no_fft=Spatial, spatial=Spatial, matched=Matched, plain_fft=PlainFFT, radial=FGM)[name]
        assert hasattr(gates[0], 'high_freq_boost') == (name not in ('spatial', 'no_fft', 'plain_fft'))
        assert sum(
            p.numel()
            for p in model.parameters()) == 16389867 - 160 * (name in ('spatial', 'no_fft', 'plain_fft'))
        assert isinstance(model.model[20].m, DirectKernel) == (name == 'no_fft')
    else:
        assert name in S6.values()
        seq = model.model
        assert type(seq[-1]).__name__ == 'RTDETRDecoder'
        assert sum(type(m).__name__ == 'RepC3' for m in seq) == 4
        expected = (2, 2, 2, 2) if name.endswith('_narrow') else (1, 1, 1, 3)
        for i, repeats in zip(stage_indices(name), expected):
            m = seq[i]
            if name.startswith('basic'):
                assert sum(isinstance(v, BasicBlock) for v in m.modules()) == repeats
            else:
                if name == S6['B'] and i > 4:
                    assert isinstance(m, TransitionRXFA) and m.down.conv.stride == (2, 2)
                    m = m.rxfa
                assert isinstance(m, C2f_RCB) and len(m.m) == repeats
