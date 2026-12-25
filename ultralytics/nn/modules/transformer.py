# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Transformer modules."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from .conv import Conv
from .utils import _get_clones, inverse_sigmoid, multi_scale_deformable_attn_pytorch

__all__ = ('TransformerEncoderLayer', 'TransformerLayer', 'TransformerBlock', 'MLPBlock', 'LayerNorm2d', 'AIFI',
           'DeformableTransformerDecoder', 'DeformableGaussianTransformerDecoder',
           'DeformableTransformerDecoderLayer', 'GaussianCombinedPositionRelationEmbedding', 'MSDeformAttn', 'MLP')


class TransformerEncoderLayer(nn.Module):
    """Defines a single layer of the transformer encoder."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
        """Initialize the TransformerEncoderLayer with specified parameters."""
        super().__init__()
        from ...utils.torch_utils import TORCH_1_9
        if not TORCH_1_9:
            raise ModuleNotFoundError(
                'TransformerEncoderLayer() requires torch>=1.9 to use nn.MultiheadAttention(batch_first=True).')
        self.ma = nn.MultiheadAttention(c1, num_heads, dropout=dropout, batch_first=True)
        # Implementation of Feedforward model
        self.fc1 = nn.Linear(c1, cm)
        self.fc2 = nn.Linear(cm, c1)

        self.norm1 = nn.LayerNorm(c1)
        self.norm2 = nn.LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

    @staticmethod
    def with_pos_embed(tensor, pos=None):
        """Add position embeddings to the tensor if provided."""
        return tensor if pos is None else tensor + pos

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with post-normalization."""
        q = k = self.with_pos_embed(src, pos)
        src2 = self.ma(q, k, value=src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward_pre(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with pre-normalization."""
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.ma(q, k, value=src2, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src2))))
        return src + self.dropout2(src2)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Forward propagates the input through the encoder module."""
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class AIFI(TransformerEncoderLayer):
    """Defines the AIFI transformer layer."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False):
        """Initialize the AIFI instance with specified parameters."""
        super().__init__(c1, cm, num_heads, dropout, act, normalize_before)

    def forward(self, x):
        """Forward pass for the AIFI transformer layer."""
        c, h, w = x.shape[1:]
        pos_embed = self.build_2d_sincos_position_embedding(w, h, c)
        # Flatten [B, C, H, W] to [B, HxW, C]
        x = super().forward(x.flatten(2).permute(0, 2, 1), pos=pos_embed.to(device=x.device, dtype=x.dtype))
        return x.permute(0, 2, 1).view([-1, c, h, w]).contiguous()

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.0):
        """Builds 2D sine-cosine position embedding."""
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], 1)[None]

class TransformerLayer(nn.Module):
    """Transformer layer https://arxiv.org/abs/2010.11929 (LayerNorm layers removed for better performance)."""

    def __init__(self, c, num_heads):
        """Initializes a self-attention mechanism using linear transformations and multi-head attention."""
        super().__init__()
        self.q = nn.Linear(c, c, bias=False)
        self.k = nn.Linear(c, c, bias=False)
        self.v = nn.Linear(c, c, bias=False)
        self.ma = nn.MultiheadAttention(embed_dim=c, num_heads=num_heads)
        self.fc1 = nn.Linear(c, c, bias=False)
        self.fc2 = nn.Linear(c, c, bias=False)

    def forward(self, x):
        """Apply a transformer block to the input x and return the output."""
        x = self.ma(self.q(x), self.k(x), self.v(x))[0] + x
        return self.fc2(self.fc1(x)) + x


class TransformerBlock(nn.Module):
    """Vision Transformer https://arxiv.org/abs/2010.11929."""

    def __init__(self, c1, c2, num_heads, num_layers):
        """Initialize a Transformer module with position embedding and specified number of heads and layers."""
        super().__init__()
        self.conv = None
        if c1 != c2:
            self.conv = Conv(c1, c2)
        self.linear = nn.Linear(c2, c2)  # learnable position embedding
        self.tr = nn.Sequential(*(TransformerLayer(c2, num_heads) for _ in range(num_layers)))
        self.c2 = c2

    def forward(self, x):
        """Forward propagates the input through the bottleneck module."""
        if self.conv is not None:
            x = self.conv(x)
        b, _, w, h = x.shape
        p = x.flatten(2).permute(2, 0, 1)
        return self.tr(p + self.linear(p)).permute(1, 2, 0).reshape(b, self.c2, w, h)


class MLPBlock(nn.Module):
    """Implements a single block of a multi-layer perceptron."""

    def __init__(self, embedding_dim, mlp_dim, act=nn.GELU):
        """Initialize the MLPBlock with specified embedding dimension, MLP dimension, and activation function."""
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for the MLPBlock."""
        return self.lin2(self.act(self.lin1(x)))


class MLP(nn.Module):
    """Implements a simple multi-layer perceptron (also called FFN)."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        """Initialize the MLP with specified input, hidden, output dimensions and number of layers."""
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        """Forward pass for the entire MLP."""
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class LayerNorm2d(nn.Module):
    """
    2D Layer Normalization module inspired by Detectron2 and ConvNeXt implementations.

    Original implementations in
    https://github.com/facebookresearch/detectron2/blob/main/detectron2/layers/batch_norm.py
    and
    https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py.
    """

    def __init__(self, num_channels, eps=1e-6):
        """Initialize LayerNorm2d with the given parameters."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        """Perform forward pass for 2D layer normalization."""
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class MSDeformAttn(nn.Module):
    """
    Multi-Scale Deformable Attention Module based on Deformable-DETR and PaddleDetection implementations.

    https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/ops/modules/ms_deform_attn.py
    """

    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4):
        """Initialize MSDeformAttn with the given parameters."""
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f'd_model must be divisible by n_heads, but got {d_model} and {n_heads}')
        _d_per_head = d_model // n_heads
        # Better to set _d_per_head to a power of 2 which is more efficient in a CUDA implementation
        assert _d_per_head * n_heads == d_model, '`d_model` must be divisible by `n_heads`'

        self.im2col_step = 64

        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        self._reset_parameters()

    def _reset_parameters(self):
        """Reset module parameters."""
        constant_(self.sampling_offsets.weight.data, 0.)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(self.n_heads, 1, 1, 2).repeat(
            1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.)
        constant_(self.attention_weights.bias.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)

    def forward(self, query, refer_bbox, value, value_shapes, value_mask=None):
        """
        Perform forward pass for multiscale deformable attention.

        https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/transformers/deformable_transformer.py

        Args:
            query (torch.Tensor): [bs, query_length, C]
            refer_bbox (torch.Tensor): [bs, query_length, n_levels, 2], range in [0, 1], top-left (0,0),
                bottom-right (1, 1), including padding area
            value (torch.Tensor): [bs, value_length, C]
            value_shapes (List): [n_levels, 2], [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
            value_mask (Tensor): [bs, value_length], True for non-padding elements, False for padding elements

        Returns:
            output (Tensor): [bs, Length_{query}, C]
        """
        bs, len_q = query.shape[:2]
        len_v = value.shape[1]
        assert sum(s[0] * s[1] for s in value_shapes) == len_v

        value = self.value_proj(value)
        if value_mask is not None:
            value = value.masked_fill(value_mask[..., None], float(0))
        value = value.view(bs, len_v, self.n_heads, self.d_model // self.n_heads)
        sampling_offsets = self.sampling_offsets(query).view(bs, len_q, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(bs, len_q, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(bs, len_q, self.n_heads, self.n_levels, self.n_points)
        # N, Len_q, n_heads, n_levels, n_points, 2
        num_points = refer_bbox.shape[-1]
        if num_points == 2:
            offset_normalizer = torch.as_tensor(value_shapes, dtype=query.dtype, device=query.device).flip(-1)
            add = sampling_offsets / offset_normalizer[None, None, None, :, None, :]
            sampling_locations = refer_bbox[:, :, None, :, None, :] + add
        elif num_points == 4:
            add = sampling_offsets / self.n_points * refer_bbox[:, :, None, :, None, 2:] * 0.5
            sampling_locations = refer_bbox[:, :, None, :, None, :2] + add
        else:
            raise ValueError(f'Last dim of reference_points must be 2 or 4, but got {num_points}.')
        output = multi_scale_deformable_attn_pytorch(value, value_shapes, sampling_locations, attention_weights)
        return self.output_proj(output)


class DeformableTransformerDecoderLayer(nn.Module):
    """
    Deformable Transformer Decoder Layer inspired by PaddleDetection and Deformable-DETR implementations.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/transformers/deformable_transformer.py
    https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/deformable_transformer.py
    """

    def __init__(self, d_model=256, n_heads=8, d_ffn=1024, dropout=0., act=nn.ReLU(), n_levels=4, n_points=4):
        """Initialize the DeformableTransformerDecoderLayer with the given parameters."""
        super().__init__()

        # Self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Cross attention
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # FFN
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.act = act
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        """Add positional embeddings to the input tensor, if provided."""
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        """Perform forward pass through the Feed-Forward Network part of the layer."""
        tgt2 = self.linear2(self.dropout3(self.act(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        return self.norm3(tgt)

    def forward(self, embed, refer_bbox, feats, shapes, padding_mask=None, attn_mask=None, query_pos=None):
        """Perform the forward pass through the entire decoder layer."""

        # Self attention
        q = k = self.with_pos_embed(embed, query_pos)
        tgt = self.self_attn(q.transpose(0, 1), k.transpose(0, 1), embed.transpose(0, 1),
                             attn_mask=attn_mask)[0].transpose(0, 1)
        embed = embed + self.dropout1(tgt)
        embed = self.norm1(embed)

        # Cross attention
        tgt = self.cross_attn(self.with_pos_embed(embed, query_pos), refer_bbox.unsqueeze(2), feats, shapes,
                              padding_mask)
        embed = embed + self.dropout2(tgt)
        embed = self.norm2(embed)

        # FFN
        return self.forward_ffn(embed)


class DeformableTransformerDecoder(nn.Module):
    """
    Implementation of Deformable Transformer Decoder based on PaddleDetection.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/transformers/deformable_transformer.py
    """

    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1):
        """Initialize the DeformableTransformerDecoder with the given parameters."""
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx

    def forward(
            self,
            embed,  # decoder embeddings
            refer_bbox,  # anchor
            feats,  # image features
            shapes,  # feature shapes
            bbox_head,
            score_head,
            pos_mlp,
            attn_mask=None,
            padding_mask=None):
        """Perform the forward pass through the entire decoder."""
        output = embed
        dec_bboxes = []
        dec_cls = []
        last_refined_bbox = None
        refer_bbox = refer_bbox.sigmoid()
        for i, layer in enumerate(self.layers):
            output = layer(output, refer_bbox, feats, shapes, padding_mask, attn_mask, pos_mlp(refer_bbox))

            bbox = bbox_head[i](output)
            refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(refer_bbox))

            if self.training:
                dec_cls.append(score_head[i](output))
                if i == 0:
                    dec_bboxes.append(refined_bbox)
                else:
                    dec_bboxes.append(torch.sigmoid(bbox + inverse_sigmoid(last_refined_bbox)))
            elif i == self.eval_idx:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox)
                break

            last_refined_bbox = refined_bbox
            refer_bbox = refined_bbox.detach() if self.training else refined_bbox

        return torch.stack(dec_bboxes), torch.stack(dec_cls)


def _position_relation(src_boxes, tgt_boxes, relation_metric='gcd', eps=1e-6):
    """Encode RS, RA, and one optional pairwise box-relation scalar.

    Args:
        src_boxes (Tensor): Source boxes in normalized ``(cx, cy, w, h)`` format, shaped ``[B, N, 4]``.
        tgt_boxes (Tensor): Target boxes in normalized ``(cx, cy, w, h)`` format, shaped ``[B, M, 4]``.
        relation_metric (str): Fifth relation entry: ``none``, ``iou``, ``giou``, ``gwd``, ``kld``, or ``gcd``.
        eps (float): Numerical stability constant.

    Returns:
        Tensor: Six features ``[RS_x, RS_y, RS_w, RS_h, relation, RA]`` shaped ``[B, N, M, 6]``.
    """
    if src_boxes.shape[-1] != 4 or tgt_boxes.shape[-1] != 4:
        raise ValueError('The relation decoder expects boxes in (cx, cy, w, h) format.')

    relation_metric = relation_metric.lower()
    supported_metrics = {'none', 'iou', 'giou', 'gwd', 'kld', 'gcd'}
    if relation_metric not in supported_metrics:
        raise ValueError(f'Unsupported relation metric {relation_metric!r}; expected one of {sorted(supported_metrics)}.')

    # Compute the distance in FP32 under mixed precision. Inverse squared widths of tiny boxes can otherwise overflow.
    output_dtype = src_boxes.dtype
    compute_dtype = torch.float32 if output_dtype in (torch.float16, torch.bfloat16) else output_dtype
    src_boxes = src_boxes.to(compute_dtype)
    tgt_boxes = tgt_boxes.to(compute_dtype)

    src_xy, src_wh = src_boxes.split((2, 2), dim=-1)
    tgt_xy, tgt_wh = tgt_boxes.split((2, 2), dim=-1)
    delta_xy = src_xy.unsqueeze(-2) - tgt_xy.unsqueeze(-3)
    src_wh = src_wh.unsqueeze(-2).clamp_min(eps)
    tgt_wh = tgt_wh.unsqueeze(-3).clamp_min(eps)
    delta_wh = src_wh - tgt_wh

    if relation_metric == 'none':
        relation_scalar = delta_xy.new_zeros(delta_xy.shape[:-1])
    elif relation_metric in {'iou', 'giou'}:
        src_half_wh = src_wh / 2.0
        tgt_half_wh = tgt_wh / 2.0
        src_xyxy = torch.cat((src_xy.unsqueeze(-2) - src_half_wh, src_xy.unsqueeze(-2) + src_half_wh), dim=-1)
        tgt_xyxy = torch.cat((tgt_xy.unsqueeze(-3) - tgt_half_wh, tgt_xy.unsqueeze(-3) + tgt_half_wh), dim=-1)
        inter_lt = torch.maximum(src_xyxy[..., :2], tgt_xyxy[..., :2])
        inter_rb = torch.minimum(src_xyxy[..., 2:], tgt_xyxy[..., 2:])
        inter_area = (inter_rb - inter_lt).clamp_min(0.0).prod(-1)
        src_area = src_wh.prod(-1)
        tgt_area = tgt_wh.prod(-1)
        union_area = (src_area + tgt_area - inter_area).clamp_min(eps)
        iou = (inter_area / union_area).clamp(0.0, 1.0)
        if relation_metric == 'iou':
            relation_scalar = iou
        else:
            enclosing_lt = torch.minimum(src_xyxy[..., :2], tgt_xyxy[..., :2])
            enclosing_rb = torch.maximum(src_xyxy[..., 2:], tgt_xyxy[..., 2:])
            enclosing_area = (enclosing_rb - enclosing_lt).clamp_min(0.0).prod(-1).clamp_min(eps)
            giou = iou - (enclosing_area - union_area) / enclosing_area
            relation_scalar = (giou + 1.0) / 2.0
    elif relation_metric == 'gwd':
        # For axis-aligned Gaussian boxes, W_2^2 reduces to center distance plus squared standard-deviation distance.
        gwd_squared = delta_xy.square().sum(-1) + (delta_wh / 2.0).square().sum(-1)
        relation_scalar = 1.0 / (1.0 + torch.sqrt(gwd_squared.clamp_min(0.0) + eps))
    elif relation_metric == 'kld':
        # Symmetrized KLD avoids choosing either box as a privileged reference distribution.
        minimum_variance = eps * eps / 4.0
        src_var = (src_wh / 2.0).square().clamp_min(minimum_variance)
        tgt_var = (tgt_wh / 2.0).square().clamp_min(minimum_variance)
        kl_src_tgt = 0.5 * (
            src_var / tgt_var + delta_xy.square() / tgt_var - 1.0 + torch.log(tgt_var / src_var)
        ).sum(-1)
        kl_tgt_src = 0.5 * (
            tgt_var / src_var + delta_xy.square() / src_var - 1.0 + torch.log(src_var / tgt_var)
        ).sum(-1)
        symmetric_kld = 0.5 * (kl_src_tgt + kl_tgt_src)
        relation_scalar = 1.0 / (1.0 + torch.sqrt(symmetric_kld.clamp_min(0.0) + eps))
    else:
        # Symmetric GCD from Eq. (20): position and scale discrepancies are normalized by both boxes.
        src_distance = (delta_xy / src_wh).square().sum(-1)
        src_shape = (delta_wh / (2.0 * src_wh)).square().sum(-1)
        tgt_distance = (delta_xy / tgt_wh).square().sum(-1)
        tgt_shape = (delta_wh / (2.0 * tgt_wh)).square().sum(-1)
        distance = 0.5 * (src_distance + src_shape + tgt_distance + tgt_shape)
        relation_scalar = torch.exp(-torch.sqrt(distance.clamp_min(0.0) + eps))

    relative_xy = torch.log1p(delta_xy.abs() / src_wh)
    relative_wh = torch.log(src_wh / tgt_wh)
    # At coincident centers, keep the signed-zero atan2 forward value but
    # give this undefined direction zero gradient, including on torch 2.2.
    dx, dy = (-delta_xy).unbind(-1)
    same = (dx == 0) & (dy == 0)
    dx = torch.where(same, torch.copysign(torch.ones_like(dx), dx.detach()), dx)
    dy = torch.where(same, dy.detach(), dy)
    angle = torch.atan2(dy, dx) / math.pi
    relation = torch.cat((relative_xy, relative_wh, relation_scalar.unsqueeze(-1), angle.unsqueeze(-1)), dim=-1)
    return relation.to(output_dtype)


def _gaussian_combined_relation(src_boxes, tgt_boxes, eps=1e-6):
    """Backward-compatible GCD relation helper."""
    return _position_relation(src_boxes, tgt_boxes, relation_metric='gcd', eps=eps)


class GaussianCombinedPositionRelationEmbedding(nn.Module):
    """Map pairwise Gaussian box relations to one additive attention bias per head."""

    def __init__(self, num_heads, hidden_dim=24, relation_metric='gcd'):
        super().__init__()
        self.relation_metric = relation_metric.lower()
        self.proj = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_heads))

    def forward(self, src_boxes, tgt_boxes=None):
        """Return a position bias with shape ``[B, num_heads, N, M]``."""
        tgt_boxes = src_boxes if tgt_boxes is None else tgt_boxes
        relation = _position_relation(src_boxes, tgt_boxes, self.relation_metric)
        return self.proj(relation).permute(0, 3, 1, 2).contiguous()


class DeformableGaussianTransformerDecoder(DeformableTransformerDecoder):
    """RT-DETR decoder with cross-layer Gaussian Combined position-relation priors."""

    def __init__(self, hidden_dim, decoder_layer, num_layers, eval_idx=-1, relation_metric='gcd'):
        super().__init__(hidden_dim, decoder_layer, num_layers, eval_idx)
        self.num_heads = decoder_layer.self_attn.num_heads
        self.relation_metric = relation_metric.lower()
        self.position_relation_embedding = GaussianCombinedPositionRelationEmbedding(
            self.num_heads, relation_metric=self.relation_metric)

    @staticmethod
    def _merge_attention_masks(position_bias, attn_mask):
        """Combine the learned float bias with RT-DETR's denoising attention mask."""
        if position_bias is None:
            return attn_mask
        position_bias = position_bias.flatten(0, 1)
        if attn_mask is None:
            return position_bias
        attn_mask = attn_mask.to(position_bias.device)
        if attn_mask.dtype == torch.bool:
            return position_bias.masked_fill(attn_mask, float('-inf'))
        return position_bias + attn_mask.to(position_bias.dtype)

    def forward(
            self,
            embed,
            refer_bbox,
            feats,
            shapes,
            bbox_head,
            score_head,
            pos_mlp,
            attn_mask=None,
            padding_mask=None):
        """Refine queries while injecting GCD relations into the next decoder layer's self-attention."""
        output = embed
        dec_bboxes = []
        dec_cls = []
        last_refined_bbox = None
        previous_output_bbox = None
        position_bias = None
        refer_bbox = refer_bbox.sigmoid()

        for i, layer in enumerate(self.layers):
            layer_attn_mask = self._merge_attention_masks(position_bias, attn_mask)
            output = layer(output, refer_bbox, feats, shapes, padding_mask, layer_attn_mask, pos_mlp(refer_bbox))

            bbox = bbox_head[i](output)
            refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(refer_bbox))
            output_bbox = refined_bbox if i == 0 else torch.sigmoid(bbox + inverse_sigmoid(last_refined_bbox))

            if self.training:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(output_bbox)
            elif i == self.eval_idx:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox)
                break

            if i < self.num_layers - 1:
                source_bbox = refer_bbox if previous_output_bbox is None else previous_output_bbox
                position_bias = self.position_relation_embedding(source_bbox, output_bbox)

            previous_output_bbox = output_bbox
            last_refined_bbox = refined_bbox
            refer_bbox = refined_bbox.detach() if self.training else refined_bbox

        return torch.stack(dec_bboxes), torch.stack(dec_cls)
