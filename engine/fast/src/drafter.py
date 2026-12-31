"""LFM3-1.7B single-stream MLX drafters.

Only verified target rows enter the context. This module predicts candidate
tokens and never emits a token on behalf of the target. See DRAFTERS.md.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import json,os
from pathlib import Path
import struct
from typing import NamedTuple

import mlx.core as mx
import numpy as np


# Official text DSpark and DFlash2 checkpoints share these dimensions.
H, KV, D, L = 2048, 512, 128, 5
TAPS = (2, 6, 10, 18, 22)
MASK, VOCAB = 124893, 128000
DT = mx.float16


def _freq_ids(freq, vocab):
    """Sorted draft shortlist, including all 140 LFM3 added IDs."""
    if vocab == VOCAB:
        return np.arange(VOCAB, dtype=np.int32)
    if not 140 <= vocab <= VOCAB:
        raise ValueError("vocab must fit the LFM3 vocabulary, including 140 special IDs")
    if freq is None:
        raise ValueError("Specify token_freq_mix.npy for a reduced draft vocabulary")
    f = np.load(freq, allow_pickle=False) if isinstance(freq, (str, Path)) else np.asarray(freq)
    if f.ndim != 1 or len(f) > VOCAB or len(f) < MASK:
        raise ValueError("Expected Liquid4All/lfm3-metal token frequency array")
    # The published .npy has 125033 entries. The rest are unused rows.
    scores = np.full(VOCAB, -np.inf, np.float64)
    scores[:len(f)] = f
    scores[MASK:MASK+140] = np.inf
    return np.sort(np.argsort(-scores, kind="stable")[:vocab]).astype(np.int32)


class _GGUF:
    """Read the public text Q4_0 draft exports directly, no torch or gguf module."""
    neon=(os.environ.get("LFM4_PORTABLE_LOAD")!="1" and
          (Path(__file__).resolve().parents[1]/"bin/prepare.dylib").is_file())
    def __init__(self, path):
        self.path = path
        self.meta = {}
        self.tensors = {}
        with open(path, 'rb') as f:
            def number(fmt):
                return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
            def string():
                return f.read(number('Q')).decode()
            def value(t, keep):
                if t == 8:
                    if keep:
                        return string()
                    size = number('Q')
                    f.seek(size, 1)
                    return None
                if t == 9:
                    sub, count = number('I'), number('Q')
                    if keep:
                        return [value(sub, True) for _ in range(count)]
                    if sub == 8:
                        for _ in range(count):
                            size = number('Q')
                            f.seek(size, 1)
                    else:
                        f.seek(struct.calcsize('<' + 'BbHhIif?xxQqd'[sub]) * count, 1)
                    return None
                return number('BbHhIif?xxQqd'[t])
            if f.read(4) != b'GGUF' or number('I') != 3:
                raise ValueError("Expected GGUF v3")
            n_tensor, n_meta = number('Q'), number('Q')
            for _ in range(n_meta):
                k, t = string(), number('I')
                self.meta[k] = value(t, k.startswith('dflash.') or k in (
                    'general.alignment', 'general.architecture', 'tokenizer.ggml.mask_token_id'))
            for _ in range(n_tensor):
                k = string()
                dims = [number('Q') for _ in range(number('I'))]
                while len(dims) > 1 and dims[-1] == 1:
                    dims.pop()
                self.tensors[k] = (tuple(reversed(dims)), number('I'), number('Q'))
            align = self.meta.get("general.alignment", 32)
            self.start = (f.tell() + align - 1) // align * align
        self.mm = np.memmap(path, mode='r', dtype=np.uint8)
        if (self.meta['general.architecture'] != 'dflash'
                or tuple(i - 1 for i in self.meta['dflash.target_layers']) != TAPS
                or self.meta.get('tokenizer.ggml.mask_token_id', MASK) != MASK
                or self.meta['dflash.block_count'] != L
                or self.meta['dflash.embedding_length'] != H
                or self.meta['dflash.attention.key_length'] != D):
            raise ValueError("Expected the text LFM3-1.7B DSpark or DFlash2 GGUF")

    def get(self, name):
        shape, typ, off = self.tensors[name]
        start = self.start + off
        n = int(np.prod(shape))
        if typ in (0, 1, 30):
            dt = {0: '<f4', 1: '<f2', 30: '<u2'}[typ]
            raw = np.frombuffer(self.mm, dtype=dt, count=n, offset=start)
            if typ == 30:
                raw = (raw.astype(np.uint32) << 16).view(np.float32)
            return mx.array(np.ascontiguousarray(raw.reshape(shape), dtype=np.float16))
        if typ not in (2, 8) or len(shape) != 2 or shape[1] % 32:
            raise ValueError(f"Unsupported tensor {name}, type {typ}, shape {shape}. Use Q4_0.")
        r, c = shape
        stride = {2: 18, 8: 34}[typ]
        blocks = self.mm[start:start + n // 32 * stride].reshape(r, -1, stride)
        if self.neon:
            from prepare import convert
            out,s=convert(blocks,typ)
            if typ==8:return mx.array(out)
            sc=mx.array(s)
            return mx.array(out),sc,-8*sc
        scale = np.ascontiguousarray(blocks[..., :2]).view('<f2').reshape(r, c // 32)
        if typ == 8:
            q = blocks[..., 2:].view('i1')
            # Dequantize only the codebooks and the rare Q8_0 linear weight.
            return mx.array((q * scale[..., None]).reshape(shape).astype(np.float16))
        # Q4_0 packs dimension j and j+16 into one byte. MLX packs adjacent
        # dimensions. Keeping d, q, b=-8*d avoids any requantization here.
        a, b = blocks[..., 2::2], blocks[..., 3::2]
        packed = np.empty((r, c // 32, 16), np.uint8)
        packed[..., :8] = (a & 15) | (b << 4)
        packed[..., 8:] = (a >> 4) | (b & 240)
        sc = mx.array(scale)
        return (mx.array(packed.view('<u4').reshape(r, c // 8)), sc, -8 * sc)


@dataclass
class DraftState:
    offset: int = 0
    keys: mx.array | None = None
    values: mx.array | None = None

    def arrays(self):
        return [] if self.keys is None else [self.keys, self.values]


class DraftTree(NamedTuple):
    """Batch size one, root included. The root's parent is -1."""
    tokens: mx.array     # [1,T] int32
    parents: mx.array    # [T] int32
    depths: mx.array     # [T] int32
    mask: mx.array       # [T,T] bool, includes diagonal and all ancestors
    paths: mx.array      # [T,7] uint32, indices into [history, tree rows]


def greedy_path(tokens, parents, target_ids, limit=None, eos=None):
    """Return verified row indices and output IDs from one target argmax per row.

    Inputs are flat host lists. A prediction at the last reached row is the
    next anchor. Call exactly once per tree; never compare logits across paths.
    """
    if not (len(tokens) == len(parents) == len(target_ids) and parents[0] == -1):
        raise ValueError("Target argmax, token and parent lists must describe one rooted tree")
    children = {(parents[i], tokens[i]): i for i in range(1, len(tokens))}
    row, rows, out = 0, [], []
    while row is not None and (limit is None or len(rows) < limit):
        token = int(target_ids[row])
        rows.append(row)
        out.append(token)
        if token == eos:
            break
        row = children.get((row, token))
    return rows, out


def _cat(weights):
    if isinstance(weights[0], tuple):
        return tuple(mx.concatenate(parts, axis=0) for parts in zip(*weights, strict=True))
    return mx.concatenate(weights, axis=0)


def _norm(x, w):
    return mx.fast.rms_norm(x, w, 1e-5)


@mx.compile
def _swiglu(x):
    g, u = mx.split(x, 2, axis=-1)
    return (mx.sigmoid(g) * g) * u


@mx.compile
def _conv(x, dynamic, base):
    # [M,2048], dynamic [M,2,128], base [2,2048]. Only taps 0,1.
    # Each group of 16 features shares two predicted increments.
    h = x.reshape(-1, 128, 16)
    prev = mx.concatenate([mx.zeros_like(h[:1]), h[:-1]], axis=0)
    a = base[0].reshape(1, 128, 16) + dynamic[:, 0, :, None]
    b = base[1].reshape(1, 128, 16) + dynamic[:, 1, :, None]
    return (a * h + b * prev).reshape(-1, H)


def _dflash_key(gg):
    flat={"fc.weight":"fc.weight","enc.output_norm.weight":"hidden_norm.weight","output_norm.weight":"norm.weight",
          "selector_hidden.weight":"candidate_selector.hidden_projection.weight",
          "selector_predecessor.weight":"candidate_selector.predecessor_codebook",
          "selector_successor.weight":"candidate_selector.successor_codebook"}
    if gg in flat:return flat[gg]
    prefix,idx,part=gg.split(".",2)
    names={"attn_q.weight":"self_attn.q_proj.weight","attn_k.weight":"self_attn.k_proj.weight",
           "attn_v.weight":"self_attn.v_proj.weight","attn_output.weight":"self_attn.out_proj.weight",
           "attn_q_norm.weight":"self_attn.q_layernorm.weight","attn_k_norm.weight":"self_attn.k_layernorm.weight",
           "attn_norm.weight":"input_layernorm.weight","ffn_norm.weight":"post_attention_layernorm.weight",
           "ffn_gate.weight":"mlp.w1.weight","ffn_down.weight":"mlp.w2.weight","ffn_up.weight":"mlp.w3.weight",
           "attn_conv_proj.weight":"attention_conv.kernel_projection.weight",
           "ffn_conv_proj.weight":"mlp_conv.kernel_projection.weight",
           "attn_conv_base":"attention_conv.base_kernel","ffn_conv_base":"mlp_conv.base_kernel"}
    if prefix!="blk":raise ValueError(gg)
    return "layers."+idx+"."+names[part]

class _Draft:
    target_layer_ids = TAPS
    is_df2 = False
    max_n = 9

    def __init__(self, path, embed, *, freq=None, vocab=VOCAB, bits=4, topk=16,
                 metal=True, window=0, qmm=None, dtype=DT, refit=None, activity=None):
        """embed is the target QuantizedEmbedding. Only draft copies change dtype.

        qmm optionally replaces standard MLX quantized matmul. Its signature is
        qmm(x, weight, scales, biases, group_size, bits) -> result.
        """
        self.embed, self.dtype, self.qmm = embed, dtype, qmm
        self.vocab, self.topk, self.window, self.metal = vocab, topk, window, metal
        if topk < 0 or topk == 1 or topk > vocab:
            raise ValueError("topk=0 for full DSpark Markov, or at least 2")
        if self.is_df2 and topk == 0:
            raise ValueError("DFlash2 requires a selector shortlist")
        if window < 0:
            raise ValueError("window must be nonnegative")
        path = Path(path)
        self.gguf = path.suffix == ".gguf"
        if self.gguf:
            if dtype != DT:
                raise ValueError("GGUF drafters use float16")
            if refit:
                if not self.is_df2:raise ValueError("Fitting is limited to the DFlash2 proposal model")
                from draft_fit import Refit
                reader=Refit(path,refit,activity=activity)
            else:reader = _GGUF(path)
            if ("dflash.selector_rank" in reader.meta) != self.is_df2:
                raise ValueError("Use the matching DSpark or DFlash2 class")
            self.group, self.bits = 32, 4
            # GGUF stores the query and key coordinates (including norm scales)
            # in NeoX order. Leave them there and rotate matching half-heads.
            self.interleaved = False
            def get(hf, gg, linear=False):
                return reader.get(gg)
        else:
            ckpt = path if path.is_file() else path / 'model.safetensors'
            cfg = json.loads((ckpt.parent / 'config.json').read_text())
            if self.is_df2:
                if (cfg['model_type']!='lfm3_dflash2_draft' or cfg['block_size']!=16
                    or tuple(cfg['target_layer_ids'])!=TAPS or cfg['hidden_size']!=H
                    or cfg['num_hidden_layers']!=L or cfg['selector_rank']!=256):
                    raise ValueError("Expected LiquidAI/LFM3-1.7B-DFlash2")
            elif (tuple(cfg['dflash_config']['target_layer_ids']) != TAPS
                    or cfg['dflash_config']['mask_token_id'] != MASK
                    or cfg['block_size'] != 9 or cfg['hidden_size'] != H
                    or cfg['num_hidden_layers'] != L or cfg['markov_rank'] != 256):
                raise ValueError("Expected LiquidAI/LFM3-1.7B-DSpark")
            self.group, self.bits = 64, bits
            self.interleaved = not cfg['rope_is_neox_style']
            weights = mx.load(str(ckpt))
            def get(hf, gg, linear=False):
                w = weights.pop(_dflash_key(gg) if self.is_df2 else hf).astype(dtype)
                if linear and bits:
                    return tuple(mx.quantize(w, group_size=64, bits=bits))
                return w
        self.fc = get("fc.weight", "fc.weight", True)
        self.hnorm = get("hidden_norm.weight", "enc.output_norm.weight")
        self.norm = get("norm.weight", "output_norm.weight")
        self.layers, ctxkv, knorm = [], [], []
        for i in range(L):
            def take(hf, gg, linear=False):
                return get(f'layers.{i}.'+hf+'.weight', f'blk.{i}.'+gg+'.weight', linear)
            q, k, v = [take('self_attn.'+x+'_proj', 'attn_'+x, True) for x in 'qkv']
            kn = take('self_attn.k_norm', 'attn_k_norm')
            ctxkv.extend([k, v])
            knorm.append(kn)
            layer = dict(
                qkv=_cat([q, k, v]), o=take('self_attn.o_proj', 'attn_output', True),
                qn=take('self_attn.q_norm', 'attn_q_norm'), kn=kn,
                an=take('input_layernorm', 'attn_norm'),
                fn=take('post_attention_layernorm', 'ffn_norm'),
                gu=_cat([take('mlp.'+x+'_proj', 'ffn_'+x, True) for x in ('gate','up')]),
                down=take('mlp.down_proj', 'ffn_down', True))
            if self.is_df2:
                for kname in ("attn", "ffn"):
                    layer[kname+'_dynamic'] = take('', kname+'_conv_proj', True)
                    layer[kname+'_base'] = get('', f'blk.{i}.{kname}_conv_base')
            self.layers.append(layer)
            mx.eval(layer)
        self.ctxkv = _cat(ctxkv)
        self.knorm = mx.stack(knorm)[:, None, None, :]
        self.pred = get("markov_head.markov_w1.weight", "selector_predecessor.weight"
                        if self.is_df2 else "markov_w1.weight")
        self.succ = get("markov_head.markov_w2.weight", "selector_successor.weight"
                        if self.is_df2 else "markov_w2.weight")
        if self.is_df2:
            self.sel = get('', 'selector_hidden.weight', True)
        else:
            self.sel = None
        # Some GGUF DSpark files may quantize the Markov codebooks as Q4_0.
        for which in ('pred', 'succ'):
            value = getattr(self, which)
            if isinstance(value, tuple):
                value = mx.dequantize(*value, group_size=32, bits=4)
            setattr(self, which, value.astype(dtype))
        self.ids = mx.array(_freq_ids(freq, vocab))
        self.head_bits = getattr(embed, 'bits', 4)
        self.head_group = getattr(embed, 'group_size', 64)
        self.head = tuple((v if vocab == VOCAB else v[self.ids]).astype(t)
                          for v, t in ((embed.weight, mx.uint32), (embed.scales, dtype),
                                       (embed.biases, dtype)))
        self.mask_embed = embed(mx.array([MASK])).astype(dtype)
        mx.eval(self.fc, self.hnorm, self.norm, self.ctxkv, self.knorm, self.pred,
                self.succ, self.ids, self.head, self.mask_embed)
        if self.sel is not None:
            mx.eval(self.sel)

    def _mm(self, x, w, head=False):
        if not isinstance(w, tuple):
            return x @ w.T
        group, bits = ((self.head_group, self.head_bits) if head else (self.group, self.bits))
        if self.qmm is not None:
            return self.qmm(x, *w, group, bits)
        return mx.quantized_matmul(x, *w, transpose=True, group_size=group, bits=bits)

    def _rope(self, x, pos):
        return mx.fast.rope(x, D, traditional=self.interleaved, base=1e6, scale=1.0, offset=pos)

    @staticmethod
    def new_state():
        return DraftState()

    def commit(self, state, taps, accepted=None, *, rows=None):
        """Append post-residual target features. rows may select a tree path.

        For a chain, accepted includes the *old* anchor. The new bonus token
        is not part of the committed state until verified as the next anchor.
        """
        if isinstance(taps, (list, tuple)):
            if len(taps) != L:
                raise ValueError("Expected five feature arrays")
            taps = mx.concatenate(taps, axis=-1)
        if taps.shape[-1] != H * L or (taps.ndim == 3 and taps.shape[0] != 1):
            raise ValueError("Expected one stream with features [T,10240] or [1,T,10240]")
        x = taps.reshape(-1, H * L)
        if rows is not None:
            if isinstance(rows, (list, tuple)):
                rows = mx.array(rows, dtype=mx.int32)
            x = x[rows.reshape(-1)]
        if accepted is not None:
            if not 0 <= accepted <= x.shape[0]:
                raise ValueError("accepted must be the number of verified input rows")
            x = x[:accepted]
        if x.shape[0] == 0:
            return
        old, total = state.offset, state.offset + x.shape[0]
        if self.window and x.shape[0] > self.window:
            old, x = total - self.window, x[-self.window:]
        t = x.shape[0]
        f = _norm(self._mm(x.astype(self.dtype), self.fc), self.hnorm)
        both = self._mm(f, self.ctxkv).reshape(t, L, 2, 4, D).transpose(2, 1, 3, 0, 4)
        k = self._rope(_norm(both[0], None) * self.knorm, old)
        v = both[1]
        if state.keys is not None and (not self.window or t < self.window):
            begin = t - self.window if self.window else 0
            k = mx.concatenate([state.keys[:, :, begin:], k], axis=2)
            v = mx.concatenate([state.values[:, :, begin:], v], axis=2)
        state.keys, state.values, state.offset = k, v, total

    def _dynamic(self, x, layer, op):
        dyn = self._mm(x, layer[op+'_dynamic']).reshape(-1, 2, 2, 128)
        base = layer[op+'_base']
        return _conv(x, dyn[:, 0], base[0]), (dyn[:, 1], base[1])

    def hidden(self, anchor, state, n=7):
        """Run the draft backbone without updating the verified context."""
        if not 1 <= n <= self.max_n:
            raise ValueError(f"Choose n between 1 and {self.max_n}")
        if state.keys is None:
            raise ValueError("Commit prompt taps before drafting")
        width = n + int(self.is_df2)
        a = anchor.reshape(1) if isinstance(anchor, mx.array) else mx.array([anchor])
        h = self.embed(a).astype(self.dtype)
        if width > 1:
            h = mx.concatenate([h, mx.broadcast_to(self.mask_embed, (width-1, H))])
        for i, layer in enumerate(self.layers):
            x = _norm(h, layer['an'])
            if self.is_df2:
                x, conv = self._dynamic(x, layer, 'attn')
            q, k, v = mx.split(self._mm(x, layer['qkv']), [H, H+KV], axis=-1)
            q = self._rope(_norm(q.reshape(1, width, 16, D), layer['qn']).transpose(0,2,1,3), state.offset)
            k = self._rope(_norm(k.reshape(1, width, 4, D), layer['kn']).transpose(0,2,1,3), state.offset)
            v = v.reshape(1, width, 4, D).transpose(0,2,1,3)
            keys = mx.concatenate([state.keys[i:i+1], k], axis=2)
            vals = mx.concatenate([state.values[i:i+1], v], axis=2)
            # The draft's masked block attends to itself bidirectionally.
            att = mx.fast.scaled_dot_product_attention(q, keys, vals, scale=D**-0.5)
            y = self._mm(att.transpose(0,2,1,3).reshape(width, H), layer['o'])
            h = h + (_conv(y, *conv) if self.is_df2 else y)
            x = _norm(h, layer['fn'])
            if self.is_df2:
                x, conv = self._dynamic(x, layer, 'ffn')
            y = self._mm(_swiglu(self._mm(x, layer['gu'])), layer['down'])
            h = h + (_conv(y, *conv) if self.is_df2 else y)
        return _norm(h[1:] if self.is_df2 else h, self.norm)

    def propose(self, anchor, state_or_taps, state=None, n=7, *, return_top2=False):
        """Return [1,n] IDs or (IDs, alternatives, logit gaps), all [1,n]."""
        if state is None:
            state = state_or_taps
        else:
            self.commit(state, state_or_taps)
        anchor = (anchor.reshape(1).astype(mx.int32) if isinstance(anchor, mx.array)
                  else mx.array([anchor], dtype=mx.int32))
        h = self.hidden(anchor, state, n)
        logits = self._mm(h, self.head, head=True)
        hp = self._mm(h, self.sel) if self.is_df2 else None
        if self.metal and self.topk in (4, 8, 16, 32) and self.dtype == DT:
            result = _metal_select(anchor, logits, self.ids, self.pred, self.succ, hp, self.topk)
        else:
            result = _select(anchor, logits, self.ids, self.pred, self.succ, hp, self.topk)
        return result if return_top2 else result[0]

    def tree(self, anchor, state, n=7, nodes=7, *, temperature=1.0):
        """Best-first expansion of a Markov/selector lattice on M4.

        n is the number of future positions and nodes excludes the anchor.
        Temperature controls only how proposals branch, never the verifier.
        """
        if self.topk not in (4, 8, 16, 32) or self.dtype != DT:
            raise ValueError("Use float16 with a shortlist of 4, 8, 16 or 32 tokens")
        if not 1 <= n <= self.max_n or not 1 <= nodes <= min(31, sum(self.topk**i for i in range(1,n+1))):
            raise ValueError("Requested tree does not fit this drafter")
        if temperature <= 0:
            raise ValueError("Draft tree temperature must be positive")
        a = (anchor.reshape(1).astype(mx.int32) if isinstance(anchor, mx.array)
             else mx.array([anchor], dtype=mx.int32))
        h = self.hidden(a, state, n)
        logits = self._mm(h, self.head, head=True)
        hp = self._mm(h, self.sel) if self.is_df2 else None
        if self.metal:
            return _metal_tree(a, logits, self.ids, self.pred, self.succ, hp,
                               self.topk, nodes, float(temperature))
        return _reference_tree(a, logits, self.ids, self.pred, self.succ, hp,
                               self.topk, nodes, float(temperature))


class DSpark(_Draft):
    """LiquidAI/LFM3-1.7B-DSpark, anchor-first Markov drafter."""


class DFlash2(_Draft):
    """LiquidAI/LFM3-1.7B-DFlash2-GGUF, dynamic conv and selector."""
    is_df2 = True
    max_n = 15


def _select(anchor, logits, ids, pred, succ, hp, k):
    # Direct, portable reference. k=0 performs all DSpark Markov corrections.
    if k:
        candidates = mx.argpartition(logits, logits.shape[1] - k, axis=-1)[:, -k:]
        unary = mx.take_along_axis(logits, candidates, axis=-1).astype(mx.float32)
        words = ids[candidates]
        embeddings = succ[words]
    else:
        unary, words, embeddings = logits.astype(mx.float32), ids, succ[ids]
    first, second, gaps = [], [], []
    prev = anchor
    for i in range(logits.shape[0]):
        p = pred[prev]
        if hp is not None:
            p = p * hp[i]
        lookup = words[i] if k else words
        code = embeddings[i] if k else embeddings
        scores = unary[i] + (code @ p.T).astype(mx.float32).reshape(-1)
        best = mx.argmax(scores, keepdims=True)
        other = mx.argmax(mx.where(mx.arange(scores.size) == best, -mx.inf, scores), keepdims=True)
        prev = lookup[best]
        first.append(prev)
        second.append(lookup[other])
        gaps.append(scores[best] - scores[other])
    return tuple(mx.stack(seq, axis=1) for seq in (first, second, gaps))


# The first pass splits each row into 32 ordered lists. Every list has K
# entries. The next pass merges them in one SIMD group per position, then
# computes the whole Markov chain in a single threadgroup. No CPU reads.
_TILE = """
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = t >> 5;
const uint tile = thread_position_in_grid.x / 256;
const uint row = thread_position_in_grid.y;
threadgroup float winners[8];
threadgroup uint where[8];
float local_values[C];
#pragma clang loop unroll(full)
for (uint j = 0; j < C; j++) {
    uint p = t + 256u * tile + 8192u * j;
    local_values[j] = p < V ? float(X[row * V + p]) : -INFINITY;
}
#pragma clang loop unroll(disable)
for (uint r = 0; r < Q; r++) {
    float v = -INFINITY;
    uint p = 0xffffffffu;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < C; j++) {
        if (local_values[j] > v) {
            v = local_values[j];
            p = t + 256u * tile + 8192u * j;
        }
    }
    float m = simd_max(v);
    uint idx = simd_min(m == v ? p : 0xffffffffu);
    if (!lane) { winners[sg] = m; where[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = lane < 8 ? winners[lane] : -INFINITY;
    uint b = lane < 8 ? where[lane] : 0xffffffffu;
    float M = simd_max(a);
    uint chosen = simd_min(a == M ? b : 0xffffffffu);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) Lists[(row * 32 + tile) * Q + r] = chosen;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < C; j++) {
        if (t + 256u * tile + 8192u * j == chosen) local_values[j] = -INFINITY;
    }
}
"""

_WALK = """
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = t >> 5;
threadgroup uint selected[15 * 32];
threadgroup float scores[32];
// Merge 32 descending lists per row. Each SIMD lane advances its own list.
if (sg < M) {
    uint cursor = (sg * 32 + lane) * Q;
    for (uint j = 0; j < Q; ++j) {
        uint p = Lists[cursor];
        float score = p < V ? float(X[sg * V + p]) : -INFINITY;
        float best = simd_max(score);
        uint arg = simd_min(score == best ? p : 0xffffffffu);
        if (!lane) selected[sg * Q + j] = min(arg, uint(V - 1));
        cursor += (arg == p);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint prev = uint(Anchor[0]);
for (uint m = 0; m < M; ++m) {
    if (sg < Q) {
        uint col = selected[m * Q + sg];
        uint word = uint(Ids[col]);
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            const uint p = 4 * lane + 128 * j;
            float4 a = float4(*(device const half4*)(Pred + prev * 256 + p));
            float4 b = float4(*(device const half4*)(Succ + word * 256 + p));
            if (DYNAMIC) a *= float4(*(device const half4*)(Hp + m * 256 + p));
            sum += dot(a, b);
        }
        float val = simd_sum(sum) + float(X[m * V + col]);
        if (!lane) scores[sg] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = lane < Q ? scores[lane] : -INFINITY;
    uint col = lane < Q ? selected[m * Q + lane] : 0xffffffffu;
    float best = simd_max(s);
    uint i = simd_min(s == best ? col : 0xffffffffu);
    float next = simd_max(col != i ? s : -INFINITY);
    uint j = simd_min(col != i && s == next ? col : 0xffffffffu);
    prev = uint(Ids[min(i, uint(V - 1))]);
    if (t == 0) {
        First[m] = int(prev);
        Second[m] = Ids[min(j, uint(V - 1))];
        Gaps[m] = best - next;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@lru_cache
def _selector_kernels():
    return (mx.fast.metal_kernel(name="lfm_draft_shortlist",
                                 input_names=["X"], output_names=["Lists"], source=_TILE),
            mx.fast.metal_kernel(name="lfm_draft_walk",
                                 input_names="X Lists Anchor Ids Pred Succ Hp".split(),
                                 output_names=["First", "Second", "Gaps"], source=_WALK))


def _metal_select(anchor, logits, ids, pred, succ, hp, k):
    n, vocab = logits.shape
    tile, walk = _selector_kernels()
    common = [('Q', k), ('V', vocab)]
    lists, = tile(inputs=[logits], template=common + [('C', (vocab+8191)//8192)],
                  grid=(8192, n, 1), threadgroup=(256, 1, 1),
                  output_shapes=[(n, 32, k)], output_dtypes=[mx.uint32])
    threads = 32 * max(k, n)
    return tuple(walk(inputs=[logits, lists, anchor, ids, pred, succ, hp if hp is not None else logits],
                      template=common + [('M', n), ('DYNAMIC', hp is not None)],
                      grid=(threads, 1, 1), threadgroup=(threads, 1, 1),
                      output_shapes=[(1, n)] * 3,
                      output_dtypes=[mx.int32, mx.int32, mx.float32]))


def _tree_host(anchor, words, logp, nodes):
    """Independent best-first priority queue for checking topology and masks."""
    import heapq
    n, k = words.shape
    tokens, parents, depths = [anchor], [-1], [0]
    paths = [[0, 1, 2, 3, 4, 5, 6]]
    mask = np.eye(nodes + 1, dtype=np.bool_)
    pending = []
    def add(parent, last_rank, score):
        d = depths[parent]
        if d < n:
            for rank in range(k):
                heapq.heappush(pending, (score - float(logp[d, last_rank, rank]), parent, rank))
    add(0, 0, 0.0)
    for i in range(1, nodes + 1):
        cost, p, rank = heapq.heappop(pending)
        tokens.append(int(words[depths[p], rank]))
        parents.append(p)
        depths.append(depths[p] + 1)
        paths.append(paths[p][-6:] + [6+i])
        mask[i] |= mask[p]
        add(i, rank, cost)
    return tokens, parents, depths, mask, paths


def _reference_tree(anchor, logits, ids, pred, succ, hp, k, nodes, temp):
    """CPU reference for draft scores and traversal. This path synchronizes."""
    x = np.asarray(logits).astype(np.float32)
    cols = np.argsort(-x, axis=1, kind="stable")[:, :k]
    unary = np.take_along_axis(x, cols, axis=1)
    words = np.asarray(ids)[cols]
    a = int(anchor.item())
    prev = np.concatenate([np.full((1, k), a, dtype=np.int32), words[:-1]])
    p = np.asarray(pred[mx.array(prev)]).astype(np.float32)
    s = np.asarray(succ[mx.array(words)]).astype(np.float32)
    if hp is not None:
        p *= np.asarray(hp).astype(np.float32)[:, None]
    edges = (p @ s.swapaxes(1, 2) + unary[:, None, :]) / temp
    edges -= edges.max(axis=-1, keepdims=True)
    edges -= np.log(np.exp(edges).sum(axis=-1, keepdims=True))
    s1 = np.exp(unary - unary[:, :1]).sum(axis=1)
    s2 = np.exp(x - unary[:, :1]).sum(axis=1)
    edges += np.minimum(np.log(s1 / s2), 0)[:, None, None]
    tokens, parents, depths, mask, paths = _tree_host(a, words, edges, nodes)
    return DraftTree(mx.array([tokens]), mx.array(parents), mx.array(depths), mx.array(mask),
                     mx.array(paths, dtype=mx.uint32))


_MERGE = """
const uint row = thread_position_in_grid.y;
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = t >> 5;
threadgroup float chosen[32];
threadgroup float red[8];
if (sg == 0) {
    uint cursor = (row * 32 + lane) * Q;
    for (uint j = 0; j < Q; ++j) {
        uint p = Lists[cursor];
        float score = p < V ? float(X[row * V + p]) : -INFINITY;
        float best = simd_max(score);
        uint arg = simd_min(score == best ? p : 0xffffffffu);
        if (!lane) {
            chosen[j] = best;
            Words[row * Q + j] = Ids[min(arg, uint(V-1))];
            Unary[row * Q + j] = best;
        }
        cursor += (arg == p);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float sum = 0.0f;
for (uint j = t; j < V; j += 256)
    sum += exp(float(X[row * V + j]) - chosen[0]);
float v = simd_sum(sum);
if (!lane) red[sg] = v;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    float den = simd_sum(lane < 8 ? red[lane] : 0.0f);
    float num = simd_sum(lane < Q ? exp(chosen[lane] - chosen[0]) : 0.0f);
    if (!lane) Mass[row] = min(0.0f, log(num / den));
}
"""

_LATTICE = """
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = t >> 5;
const uint row = thread_position_in_grid.y;
const uint prior = thread_position_in_grid.x / (32 * Q);
const uint prev = row ? uint(Words[(row-1)*Q + prior]) : uint(Anchor[0]);
const uint word = uint(Words[row*Q + sg]);
threadgroup float scores[32];
float sum = 0.0f;
#pragma clang loop unroll(full)
for (uint j = 0; j < 2; j++) {
    const uint p = lane * 4 + j * 128;
    float4 a = float4(*(device const half4*)(Pred + prev * 256 + p));
    float4 b = float4(*(device const half4*)(Succ + word * 256 + p));
    if (DYNAMIC) a *= float4(*(device const half4*)(Hp + row * 256 + p));
    sum += dot(a, b);
}
float corr = simd_sum(sum);
if (!lane) scores[sg] = (corr + Unary[row * Q + sg]) / Temp[0];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    float s = lane < Q ? scores[lane] : -INFINITY;
    float m = simd_max(s);
    float den = simd_sum(exp(s - m));
    if (lane < Q) LogP[(row * Q + prior) * Q + lane] = (s-m) - log(den) + Mass[row];
}
"""

# One SIMD group. Lane i owns row i and its best remaining child. At every
# expansion only two frontiers change: the winner's old parent and the winner.
# A bitset tracks consumed arcs per row, another tracks the attention mask.
_EXPAND = """
const uint lane = thread_index_in_simdgroup;
int token = Anchor[0], parent = -1;
uint depth = 0, seen = 0, path = 1u, rank = 0;
float score = 0.0f;
float init = lane < Q ? LogP[lane] : -INFINITY;
float best = simd_max(init);
uint winner = simd_min(init == best ? lane : 32u);
float offer = lane == 0 ? best : -INFINITY;
#pragma clang loop unroll(disable)
for (uint child = 1; child <= N; ++child) {
    float next = simd_max(offer);
    uint p = simd_min(offer == next ? lane : 32u);
    uint r = simd_shuffle(winner, p);
    uint d = simd_shuffle(depth, p) + 1;
    uint taken = simd_shuffle(seen, p) | (1u << r);
    uint ancestry = simd_shuffle(path, p) | (1u << child);
    uint prev_rank = simd_shuffle(rank, p);
    float prev_score = simd_shuffle(score, p);
    float a = -INFINITY, b = -INFINITY;
    if (lane < Q && !(taken & (1u << lane)))
        a = prev_score + LogP[((d-1) * Q + prev_rank) * Q + lane];
    if (lane < Q && d < M)
        b = next + LogP[(d * Q + r) * Q + lane];
    float pa = simd_max(a), pb = simd_max(b);
    uint ia = simd_min(a == pa ? lane : 32u);
    uint ib = simd_min(b == pb ? lane : 32u);
    if (lane == p) { seen = taken; offer = pa; winner = ia; }
    if (lane == child) {
        token = Words[(d-1) * Q + r]; parent = int(p); depth = d;
        seen = 0; path = ancestry; rank = r;
        score = next; offer = pb; winner = ib;
    }
}
if (lane <= N) {
    Tokens[lane] = token; Parents[lane] = parent; Depths[lane] = int(depth);
    for (uint j = 0; j <= N; ++j) Mask[lane * (N+1) + j] = (path & (1u << j)) != 0;
    uint hist = 5u;
    for (int j = 6; j >= 0; --j) {
        uint v;
        if (path) {
            uint pos = 31u - clz(path);
            v = pos + 6u;
            path ^= (1u << pos);
        } else {
            v = hist--;
        }
        Paths[lane * 7 + j] = v;
    }
}
"""


@lru_cache
def _planner_kernels():
    def make(name, inputs, outputs, source):
        return mx.fast.metal_kernel(name='lfm_draft_'+name, input_names=inputs.split(),
                                    output_names=outputs.split(), source=source)
    return (make("merge", "X Lists Ids", "Words Unary Mass", _MERGE),
            make("lattice", "Words Unary Mass Anchor Pred Succ Hp Temp", "LogP", _LATTICE),
            make("expand", "Words Anchor LogP", "Tokens Parents Depths Mask Paths", _EXPAND))


def _metal_tree(anchor, logits, ids, pred, succ, hp, k, nodes, temp):
    n, vocab = logits.shape
    tile, _ = _selector_kernels()
    merge, lattice, expand = _planner_kernels()
    common = [('Q', k), ('V', vocab)]
    lists, = tile(inputs=[logits], template=common + [('C', (vocab+8191)//8192)],
                  grid=(8192, n, 1), threadgroup=(256, 1, 1),
                  output_shapes=[(n, 32, k)], output_dtypes=[mx.uint32])
    words, unary, mass = merge(inputs=[logits, lists, ids], template=common,
                               grid=(256, n, 1), threadgroup=(256, 1, 1),
                               output_shapes=[(n,k), (n,k), (n,)],
                               output_dtypes=[mx.int32, mx.float32, mx.float32])
    logp, = lattice(inputs=[words, unary, mass, anchor, pred, succ,
                             hp if hp is not None else logits, mx.array([temp], dtype=mx.float32)],
                    template=[('Q', k), ('DYNAMIC', hp is not None)],
                    grid=(32*k*k, n, 1), threadgroup=(32*k, 1, 1),
                    output_shapes=[(n,k,k)], output_dtypes=[mx.float32])
    size = nodes + 1
    return DraftTree(*expand(inputs=[words, anchor, logp],
                             template=[('Q', k), ('M', n), ('N', nodes)],
                             grid=(32,1,1), threadgroup=(32,1,1),
                             output_shapes=[(1,size), (size,), (size,), (size,size), (size,7)],
                             output_dtypes=[mx.int32, mx.int32, mx.int32, mx.bool_, mx.uint32]))
