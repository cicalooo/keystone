"""Reblock selection: content-clustered 64-token video blocks for the sparse call.

Grouping target-video tokens into similar blocks, routing them by top-k and
covering the skipped blocks with anchor-reweighted summaries keeps more
attention mass per kernel block. Original design based on the underlying
math; no external code is used and no patched kernel is needed.

Per call (per layer, per sampled step):

* Order. Keys are mapped through the Cholesky factor of the queries' second
  moment (estimated from one query per 64 video tokens sampled at uniform
  midpoints along the 3D Skilling Hilbert curve of the video grid), so cosine
  distance follows how differently the queries see them. A multi-way
  Landmark-Tree-v2 clustering hierarchy (power-of-two outer fanouts up to 16,
  32 contiguous-interval midpoint landmarks per node, farthest-pair cosine
  proxy splits with capacity-balanced raw weighted-mean center updates, batched
  GEMM token scoring, and stable parent-order partitioning) cuts the video rows
  into full 64-row blocks per batch row and head. Queries reuse the key order
  (q from k), so one permutation serves Q, K and V.
* Scope. Rows before the target video (text, references, audio) and the
  ``video % 64`` highest-norm video rows sit in zero-padded prefix tiles that
  are exact keys and dense queries. Only target video -> target video is sparse.
* Tail. ``reweighted`` scores every skipped video block for a query as
  ``q.k_bar*scale + log_mass`` with value ``v_bar``, where ``k_bar``/``v_bar``
  are the block softmax average at a float32 per-head anchor (the mean video
  query) and ``log_mass`` is that softmax's entropy (the missing effective
  token count). It runs as one flex_attention call over the selected blocks
  plus the summary rows. ``pooled`` and ``off`` use Kitchen ``sol_attn``'s
  own pooled tail or none on the reblocked order.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import pause_malloc_graph

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

BLOCK = 64
SUMMARIES = ("reweighted", "pooled", "off")
HEAD_CHUNK = 8
MAX_FANOUT = 16
LANDMARKS = 32
_FLEX = None
_PROBE = {}
_TREE_LEVELS = {}
_SAMPLE_CACHE = {}
_UPPER_TRI = {}


# ---------------------------------------------------------------- order

def video_span(layout, tokens):
    """(start, end) of the target-video rows, or None when reblock must stay dense."""
    if layout is None or getattr(layout, "seq_len", None) != tokens:
        return None
    segments = tuple(getattr(layout, "segments", ()) or ())
    if not segments or segments[-1][2] != "video":
        return None
    start, end = int(segments[-1][0]), int(segments[-1][1])
    if end != tokens or end - start < 2 * BLOCK:
        return None
    return start, end


def video_grid(layout, n_video):
    """(T, H, W) token grid of the target video from ``layout.signature``, or None."""
    signature = getattr(layout, "signature", None)
    if not signature or len(signature) != 5:
        return None
    try:
        _, latent_t, latent_h, latent_w, _ = signature
        grid = (int(latent_t), int(latent_h) // 2, int(latent_w) // 2)
    except (TypeError, ValueError):
        return None
    if any(axis < 1 for axis in grid) or grid[0] * grid[1] * grid[2] != n_video:
        return None
    return grid


def hilbert_order_3d(grid, device=None):
    """Raster indices ``0..T*H*W-1`` sorted along the 3D Skilling Hilbert curve."""
    t, h, w = (int(x) for x in grid)
    n = t * h * w
    if n <= 1:
        return torch.zeros(n, dtype=torch.int64, device=device)
    bits = max(1, (max(t, h, w) - 1).bit_length())
    idx = torch.arange(n, dtype=torch.int64, device=device)
    z = idx % w
    y = (idx // w) % h
    x = idx // (h * w)
    coords = [x, y, z]
    q = 1 << (bits - 1)
    while q > 1:
        p = q - 1
        for i in range(3):
            mask = (coords[i] & q) != 0
            coords[0] = torch.where(mask, coords[0] ^ p, coords[0])
            invert = (~mask) & (((coords[0] ^ coords[i]) & p) != 0)
            t_bits = (coords[0] ^ coords[i]) & p
            coords[0] = torch.where(invert, coords[0] ^ t_bits, coords[0])
            coords[i] = torch.where(invert, coords[i] ^ t_bits, coords[i])
        q >>= 1
    for i in range(1, 3):
        coords[i] = coords[i] ^ coords[i - 1]
    t_acc = torch.zeros_like(coords[0])
    q = 1 << (bits - 1)
    while q > 1:
        mask = (coords[2] & q) != 0
        t_acc = torch.where(mask, t_acc ^ (q - 1), t_acc)
        q >>= 1
    for i in range(3):
        coords[i] = coords[i] ^ t_acc
    code = torch.zeros_like(idx)
    for b in range(bits - 1, -1, -1):
        bit0 = (coords[0] >> b) & 1
        bit1 = (coords[1] >> b) & 1
        bit2 = (coords[2] >> b) & 1
        code = (code << 3) | (bit0 << 2) | (bit1 << 1) | bit2
    return torch.argsort(code, stable=True)


def hilbert_midpoint_indices(grid, count, device=None):
    """``count`` video-local token indices at uniform midpoints of the 3D Hilbert curve."""
    order = hilbert_order_3d(grid, device=device)
    n = int(order.numel())
    k = max(1, min(int(count), n))
    pos = ((2 * torch.arange(k, dtype=torch.int64, device=order.device) + 1) * n) // (2 * k)
    return order.index_select(0, pos.clamp_(0, n - 1))


def _sample_indices(n_video, count, device, grid=None):
    """Cached query sample indices: 3D Hilbert midpoints when ``grid`` is known,
    else phase-shifted uniform interval midpoints."""
    if grid is not None:
        grid = tuple(int(x) for x in grid)
        if len(grid) != 3 or grid[0] * grid[1] * grid[2] != n_video:
            grid = None
    key = (int(n_video), int(count), grid, str(device))
    hit = _SAMPLE_CACHE.get(key)
    if hit is not None:
        return hit
    k = max(1, min(int(count), int(n_video)))
    with pause_malloc_graph():
        if grid is not None:
            idx = hilbert_midpoint_indices(grid, k, device=device)
        else:
            i = torch.arange(k, dtype=torch.int64, device=device)
            starts = (i * n_video) // k
            ends = ((i + 1) * n_video) // k
            spans = (ends - starts).clamp_min(1)
            idx = (starts + ((spans // 2) + i) % spans).clamp_(0, n_video - 1)
        if len(_SAMPLE_CACHE) >= 32:
            _SAMPLE_CACHE.clear()
        _SAMPLE_CACHE[key] = idx
    return idx


def key_features(q, k, ridge=1e-3, sample_indices=None):
    """Keys seen through the queries: ``k @ L`` with ``L L^T = E[q q^T] + ridge``.

    ``q`` is ``(G, V, D)`` or pre-sampled ``(G, S, D)``; ``k`` is ``(G, V, D)``.
    The second moment comes from one query per 64 rows. A failed factorisation
    falls back to the raw keys.
    """
    if sample_indices is not None:
        sample = q.index_select(1, sample_indices)
    elif q.shape[1] == k.shape[1] and q.shape[1] >= BLOCK:
        sample = q.index_select(1, _sample_indices(q.shape[1], q.shape[1] // BLOCK, q.device))
    else:
        sample = q
    if sample.shape[1] == 0:
        sample = q
    sample = sample.float()
    d = q.shape[-1]
    m2 = torch.bmm(sample.transpose(1, 2), sample) * (1.0 / max(1, sample.shape[1]))
    m2 = 0.5 * (m2 + m2.transpose(1, 2))
    lam = ridge * m2.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-6)
    eye = torch.eye(d, device=q.device, dtype=torch.float32)
    m2 = m2 + lam.view(-1, 1, 1) * eye
    factor, info = torch.linalg.cholesky_ex(m2, check_errors=False)
    factor = torch.where((info == 0).view(-1, 1, 1), factor, eye.expand_as(factor))
    if k.is_cuda and k.dtype in (torch.bfloat16, torch.float16):
        return torch.bmm(k, factor.to(dtype=k.dtype).contiguous())
    return torch.bmm(k.float(), factor)


def _probe_vector(d, device, dtype=torch.float32):
    key = (d, str(device), str(dtype))
    hit = _PROBE.get(key)
    if hit is None:
        with pause_malloc_graph():
            hit = torch.linspace(1.0, -1.0, d, device=device, dtype=dtype)
        _PROBE[key] = hit
    return hit


def _upper_tri(n, device):
    key = (n, str(device))
    hit = _UPPER_TRI.get(key)
    if hit is None:
        with pause_malloc_graph():
            hit = torch.triu(torch.ones((n, n), dtype=torch.bool, device=device), diagonal=1)
        _UPPER_TRI[key] = hit
    return hit


def _tree_levels(n_blocks, device):
    """Landmark-Tree-v2 outer level schedule for ``n_blocks`` 64-token blocks.

    At each outer level all active nodes (``c >= 2``) advance by the same number
    of balanced binary halvings ``k_depth = min(4, log2(min_c))`` (fanout up to
    16). By induction active nodes at any outer level have at most two distinct
    block sizes, so all active nodes in a size group share one landmark midpoint
    table, one capacity schedule, and one batched GEMM. Built once on the host
    and cached on ``device``; planning never copies or syncs.
    """
    key = (int(n_blocks), str(device))
    hit = _TREE_LEVELS.get(key)
    if hit is not None:
        return hit
    with pause_malloc_graph():
        levels = []
        nodes = [(0, int(n_blocks))]
        while any(c > 1 for _, c in nodes):
            active = [(s, c) for s, c in nodes if c > 1]
            c_min = min(c for _, c in active)
            k_depth = min(4, c_min.bit_length() - 1)
            distinct_c = sorted({c for _, c in active}, reverse=True)
            groups = []
            for c in distinct_c:
                starts_c = [s for s, cn in active if cn == c]
                p_g = len(starts_c)
                n_tok = c * BLOCK
                contig = (starts_c[-1] - starts_c[0] + c == p_g * c)
                if contig:
                    pos_spec = (starts_c[0] * BLOCK, (starts_c[0] + p_g * c) * BLOCK)
                else:
                    ranges = [torch.arange(s * BLOCK, (s + c) * BLOCK, dtype=torch.int64)
                              for s in starts_c]
                    pos_spec = torch.cat(ranges, dim=0).to(device=device)
                l_idx = torch.arange(LANDMARKS, dtype=torch.int64, device=device)
                l_starts = (l_idx * n_tok) // LANDMARKS
                l_ends = ((l_idx + 1) * n_tok) // LANDMARKS
                l_lens = (l_ends - l_starts).clamp_min(1)
                midpoints = l_starts + ((l_lens // 2) + l_idx) % l_lens
                weights0 = l_lens.to(dtype=torch.float32)
                sub_counts = [c]
                depth_specs = []
                for _ in range(k_depth):
                    left_counts = [(m + 1) // 2 for m in sub_counts]
                    right_counts = [m // 2 for m in sub_counts]
                    left_caps = torch.tensor([lc * BLOCK for lc in left_counts],
                                             dtype=torch.float32, device=device)
                    tag_parts = []
                    for u, (lc, rc) in enumerate(zip(left_counts, right_counts)):
                        tag_parts.extend([2 * u] * (lc * BLOCK))
                        tag_parts.extend([2 * u + 1] * (rc * BLOCK))
                    child_tag_sorted = torch.tensor(tag_parts, dtype=torch.int64, device=device)
                    depth_specs.append((left_caps, int(left_counts[0] * BLOCK), child_tag_sorted))
                    sub_counts = [child for lc, rc in zip(left_counts, right_counts)
                                  for child in (lc, rc)]
                groups.append((p_g, n_tok, contig, pos_spec, k_depth, midpoints, weights0,
                               tuple(depth_specs)))
            levels.append(tuple(groups))
            next_nodes = []
            for s, c in nodes:
                if c <= 1:
                    next_nodes.append((s, c))
                else:
                    cur = [(s, c)]
                    for _ in range(k_depth):
                        cur = [child for cs, cc in cur
                               for child in ((cs, (cc + 1) // 2), (cs + (cc + 1) // 2, cc // 2))]
                    next_nodes.extend(cur)
            nodes = next_nodes
        _TREE_LEVELS[key] = tuple(levels)
    return _TREE_LEVELS[key]


def _partition_landmark_weights(scores, weights, left_cap):
    """Split landmark ``weights`` ``(N, L)`` into ``(w_left, w_right)`` so the
    highest-scoring landmarks fill ``left_cap`` ``(N, 1)`` exactly."""
    order = scores.argsort(dim=-1, descending=True)
    w_sorted = weights.gather(1, order)
    cum = w_sorted.cumsum(dim=-1)
    prev = cum - w_sorted
    w_left_sorted = (left_cap - prev).clamp(min=0.0).minimum(w_sorted)
    w_left = torch.zeros_like(weights)
    w_left.scatter_(1, order, w_left_sorted)
    return w_left, (weights - w_left).clamp_min(0.0)


def _proxy_split_directions(landmarks, dist, weights0, depth_specs, updates, probe):
    """Build ``(M, 2^K - 1, D)`` unit split directions on the 32 landmarks."""
    m, n_land, d = landmarks.shape
    tri = _upper_tri(n_land, landmarks.device).unsqueeze(0)
    weights = weights0.view(1, 1, n_land).expand(m, 1, n_land).contiguous()
    n_updates = int(updates)
    n_rounds = max(1, n_updates)
    probe_v = probe.view(1, -1)
    dirs_by_depth = []
    for r, (left_caps, _, _) in enumerate(depth_specs):
        br = 1 << r
        mb = m * br
        w_flat = weights.reshape(mb, n_land)
        lm_flat = landmarks.unsqueeze(1).expand(m, br, n_land, d).reshape(mb, n_land, d)
        dist_flat = dist.unsqueeze(1).expand(m, br, n_land, n_land).reshape(mb, n_land, n_land)
        active = w_flat > 1e-5
        valid = active.unsqueeze(2) & active.unsqueeze(1) & tri
        has_pair = valid.flatten(1).any(dim=1).view(mb, 1, 1)
        valid = torch.where(has_pair, valid, tri)
        masked_dist = torch.where(valid, dist_flat, dist_flat.new_full((), -1e9))
        pair_idx = masked_dist.flatten(1).argmax(dim=1)
        i_idx = (pair_idx // n_land).view(mb, 1, 1).expand(mb, 1, d)
        j_idx = (pair_idx % n_land).view(mb, 1, 1).expand(mb, 1, d)
        left_seed = lm_flat.gather(1, i_idx).squeeze(1)
        right_seed = lm_flat.gather(1, j_idx).squeeze(1)
        direction = F.normalize(left_seed - right_seed + 0.05 * probe_v, dim=-1)
        cap_flat = left_caps.view(1, br, 1).expand(m, br, 1).reshape(mb, 1)
        w_left = w_right = None
        for _ in range(n_rounds):
            scores = torch.bmm(lm_flat, direction.unsqueeze(-1)).squeeze(-1)
            w_left, w_right = _partition_landmark_weights(scores, w_flat, cap_flat)
            if n_updates > 0:
                l_sum = torch.bmm(w_left.unsqueeze(1), lm_flat).squeeze(1)
                r_sum = torch.bmm(w_right.unsqueeze(1), lm_flat).squeeze(1)
                l_mean = l_sum / w_left.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                r_mean = r_sum / w_right.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                direction = F.normalize(l_mean - r_mean + 1e-4 * probe_v, dim=-1)
        dirs_by_depth.append(direction.reshape(m, br, d))
        if r + 1 < len(depth_specs):
            weights = torch.stack(
                (w_left.reshape(m, br, n_land), w_right.reshape(m, br, n_land)),
                dim=2).reshape(m, 2 * br, n_land)
    return torch.cat(dirs_by_depth, dim=1)


def balanced_order(x, n_blocks, updates=1):
    """Permutation of ``x``'s rows (``(G, n_blocks*64, D)``) where each run of
    64 rows is one cluster.

    Landmark-Tree-v2 hierarchy: each outer level advances all active nodes by up
    to 4 binary depths (fanout up to 16) using 32 contiguous-interval midpoint
    landmarks per node, farthest-pair cosine seeds, ``updates`` capacity-balanced
    weighted-mean center refinements, one batched GEMM per size group, and a
    stable branch-tag sort that preserves ``parent_order`` inside every child
    and leaf 64-token block. All on device, no host syncs.
    """
    g, n, d = x.shape
    unit = F.normalize(x.float(), dim=-1)
    order = torch.arange(n, device=x.device, dtype=torch.int64).expand(g, n).contiguous()
    probe = _probe_vector(d, x.device, torch.float32)
    for level_idx, groups in enumerate(_tree_levels(n_blocks, x.device)):
        for p_g, n_tok, contig, pos_spec, k_depth, midpoints, weights0, depth_specs in groups:
            m = g * p_g
            if contig:
                t0, t1 = pos_spec
                sub_order = order[:, t0:t1].reshape(m, n_tok)
            else:
                sub_order = order.index_select(1, pos_spec).reshape(m, n_tok)
            if level_idx == 0 and p_g == 1 and contig and pos_spec == (0, n):
                feat = unit
            else:
                gather_idx = sub_order.reshape(g, p_g * n_tok, 1).expand(-1, -1, d)
                feat = unit.gather(1, gather_idx).reshape(m, n_tok, d)
            landmarks = feat.index_select(1, midpoints)
            dist = 1.0 - torch.bmm(landmarks, landmarks.transpose(1, 2))
            directions = _proxy_split_directions(
                landmarks, dist, weights0, depth_specs, updates, probe)
            all_scores = torch.bmm(feat, directions.transpose(1, 2))
            if k_depth == 1:
                score = all_scores.squeeze(-1)
                left_cap_int = depth_specs[0][1]
                top_idx = score.topk(left_cap_int, dim=-1, largest=True, sorted=False).indices
                tag = torch.ones((m, n_tok), dtype=torch.int8, device=x.device)
                tag.scatter_(1, top_idx, 0)
                new_sub = sub_order.gather(1, tag.argsort(dim=-1, stable=True))
            else:
                tag = torch.zeros((m, n_tok), dtype=torch.int64, device=x.device)
                for r, (_, _, child_tag_sorted) in enumerate(depth_specs):
                    split_idx = ((1 << r) - 1) + tag
                    score = all_scores.gather(2, split_idx.unsqueeze(-1)).squeeze(-1)
                    key = tag.to(torch.float32) - 0.49 * torch.tanh(score)
                    idx = key.argsort(dim=-1, stable=True)
                    tag.scatter_(1, idx, child_tag_sorted.unsqueeze(0).expand(m, -1))
                new_sub = sub_order.gather(1, tag.argsort(dim=-1, stable=True))
            if contig:
                t0, t1 = pos_spec
                order[:, t0:t1] = new_sub.reshape(g, p_g * n_tok)
            else:
                order.scatter_(1, pos_spec.unsqueeze(0).expand(g, -1),
                               new_sub.reshape(g, p_g * n_tok))
            del feat, landmarks, dist, directions, all_scores, tag, new_sub
    return order


def _split_spare(feat, spare):
    """(kept rows in packed order, ``spare`` highest-norm rows ascending)."""
    g, n, _ = feat.shape
    rows = torch.arange(n, device=feat.device).expand(g, n)
    if spare == 0:
        return rows, rows[:, :0]
    out = feat.float().norm(dim=-1).topk(spare, dim=-1).indices.sort(-1).values
    keep = torch.ones(g, n, dtype=torch.bool, device=feat.device)
    keep.scatter_(1, out, False)
    kept = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True)[:, :n - spare]
    return kept, out


def build_reblock_plan(q, k, span, *, updates=1, head_chunk=HEAD_CHUNK, layout=None, grid=None,
                       compact=False):
    """Plan for ``(B, T, H, D)`` q/k, or None when the video is too short.

    ``src`` ``(B, H, n)`` maps a plan row to a packed row (-1 is pad), ``inv``
    ``(B, H, T)`` maps back. When ``compact=True``, ``src`` and ``inv`` store
    only the reblocked suffix starting at ``video_start`` as ``int32`` (with
    ``suffix=True``), omitting the shared identity prefix. ``block_len``
    (shared) is the live count of each 64-row tile; the first ``n_prefix``
    tiles are exact prefix tiles.
    """
    b, t, h, d = k.shape
    start, end = span
    n_video = end - start
    n_full = n_video // BLOCK
    if n_full < 2:
        return None
    spare = n_video - n_full * BLOCK
    device = k.device
    if grid is None and layout is not None:
        grid = video_grid(layout, n_video)
    sample_idx = _sample_indices(n_video, n_full, device, grid=grid)
    order = torch.empty(b, h, n_full * BLOCK, dtype=torch.int64, device=device)
    spares = torch.empty(b, h, spare, dtype=torch.int64, device=device)
    # Sample 1/64th of Q along the 3D Hilbert curve before permuting heads (64x less Q copy).
    qs = q.index_select(1, sample_idx + start).permute(0, 2, 1, 3).reshape(
        b * h, int(sample_idx.numel()), d)
    k_vid = k[:, start:end]
    kv_all = None if b == 1 else k_vid.permute(0, 2, 1, 3).reshape(b * h, n_video, d)
    order, spares = order.view(b * h, -1), spares.view(b * h, -1)
    for g0 in range(0, b * h, head_chunk):
        g1 = min(b * h, g0 + head_chunk)
        k_chunk = (k_vid[0, :, g0:g1].transpose(0, 1).contiguous()
                   if kv_all is None else kv_all[g0:g1])
        feat = key_features(qs[g0:g1], k_chunk)
        del k_chunk
        keep, out = _split_spare(feat, spare)
        if spare == 0:
            kept_feat = feat
        else:
            kept_feat = feat.gather(1, keep.unsqueeze(-1).expand(-1, -1, d))
            del feat
        local = balanced_order(kept_feat, n_full, updates)
        del kept_feat
        order[g0:g1] = (local if spare == 0 else keep.gather(1, local)) + start
        spares[g0:g1] = out + start
        del keep, out, local
    del qs, kv_all
    order, spares = order.view(b, h, -1), spares.view(b, h, -1)
    head_rows = start + spare
    n_prefix = (head_rows + BLOCK - 1) // BLOCK
    n = (n_prefix + n_full) * BLOCK
    live = torch.ones(n, dtype=torch.bool, device=device)
    live[head_rows:n_prefix * BLOCK] = False
    if compact:
        src = torch.full((b, h, n - start), -1, dtype=torch.int32, device=device)
        if spare:
            src[..., :spare] = spares.to(torch.int32)
        src[..., n_prefix * BLOCK - start:] = order.to(torch.int32)
        inv = torch.empty((b, h, n_video), dtype=torch.int32, device=device)
        if spare:
            spare_dst = torch.arange(start, head_rows, dtype=torch.int32, device=device)
            inv.scatter_(2, spares - start, spare_dst.expand(b, h, spare))
        order_dst = torch.arange(n_prefix * BLOCK, n, dtype=torch.int32, device=device)
        inv.scatter_(2, order - start, order_dst.expand(b, h, n_full * BLOCK))
    else:
        src = torch.full((b, h, n), -1, dtype=torch.int64, device=device)
        src[..., :start] = torch.arange(start, device=device)
        src[..., start:head_rows] = spares
        src[..., n_prefix * BLOCK:] = order
        inv = torch.empty(b, h, t, dtype=torch.int64, device=device)
        live_idx = torch.cat([torch.arange(head_rows, device=device),
                              torch.arange(n_prefix * BLOCK, n, device=device)])
        inv.scatter_(2, src.index_select(2, live_idx), live_idx.expand(b, h, t).contiguous())
    del order, spares
    block_len = torch.full((n // BLOCK,), BLOCK, dtype=torch.int32, device=device)
    if n_prefix:
        block_len[n_prefix - 1] = head_rows - (n_prefix - 1) * BLOCK
    return {"n": n, "n_prefix": n_prefix, "n_video_blocks": n_full, "src": src, "inv": inv,
            "live": live, "block_len": block_len, "dead": (head_rows, n_prefix * BLOCK),
            "video_start": start, "suffix": bool(compact)}


# ---------------------------------------------------------------- fused gather / scatter

if _HAS_TRITON:
    @triton.jit
    def _gather_qkv_kernel(
        q_ptr, k_ptr, v_ptr, src_ptr, oq_ptr, ok_ptr, ov_ptr,
        stride_qb, stride_qt, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_sb, stride_sh,
        stride_ob, stride_on, stride_oh,
        n_rows, h_count,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        if pid_n >= n_rows:
            return
        bi = pid_bh // h_count
        hi = pid_bh - bi * h_count
        src_idx = tl.load(src_ptr + bi * stride_sb + hi * stride_sh + pid_n).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        out_base = bi * stride_ob + pid_n * stride_on + hi * stride_oh + d_offs
        if src_idx < 0:
            zero = tl.zeros((BLOCK_D,), dtype=tl.float32)
            tl.store(oq_ptr + out_base, zero)
            tl.store(ok_ptr + out_base, zero)
            tl.store(ov_ptr + out_base, zero)
        else:
            q_val = tl.load(q_ptr + bi * stride_qb + src_idx * stride_qt + hi * stride_qh + d_offs)
            k_val = tl.load(k_ptr + bi * stride_kb + src_idx * stride_kt + hi * stride_kh + d_offs)
            v_val = tl.load(v_ptr + bi * stride_vb + src_idx * stride_vt + hi * stride_vh + d_offs)
            tl.store(oq_ptr + out_base, q_val)
            tl.store(ok_ptr + out_base, k_val)
            tl.store(ov_ptr + out_base, v_val)

    @triton.jit
    def _scatter_out_kernel(
        out_ptr, inv_ptr, packed_ptr,
        stride_ob, stride_on, stride_oh,
        stride_ib, stride_ih,
        stride_pb, stride_pt, stride_ph,
        t_rows, h_count,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        if pid_t >= t_rows:
            return
        bi = pid_bh // h_count
        hi = pid_bh - bi * h_count
        plan_idx = tl.load(inv_ptr + bi * stride_ib + hi * stride_ih + pid_t).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        val = tl.load(out_ptr + bi * stride_ob + plan_idx * stride_on + hi * stride_oh + d_offs)
        tl.store(packed_ptr + bi * stride_pb + pid_t * stride_pt + hi * stride_ph + d_offs, val)


def _can_use_triton_perm(tensor, idx, d):
    return (_HAS_TRITON and tensor.is_cuda and idx.is_cuda
            and d in (16, 32, 64, 128) and tensor.stride(-1) == 1 and idx.stride(-1) == 1)


def gather_heads(q, k, v, src, dead=None, video_start=None, suffix=False):
    """``(B, T, H, D)`` rows into plan order per batch row and head. Pad rows are zero.

    ``dead`` ``(lo, hi)`` is the plan's pad slice; ``video_start`` is the shared
    conditioning prefix length (rows ``0..video_start`` are identical across all
    heads and copied in one contiguous slice). When ``suffix=True``, ``src`` holds
    only rows ``video_start..n``. On CUDA, a single fused Triton kernel gathers
    Q, K and V simultaneously.
    """
    b, h, src_len = src.shape
    d = q.shape[-1]
    v_start = 0 if video_start is None else max(0, min(int(video_start), q.shape[1]))
    if suffix:
        n = v_start + src_len
        src_s = src
    else:
        n = src_len
        v_start = min(v_start, n)
        src_s = src[:, :, v_start:]
    if (_can_use_triton_perm(q, src_s, d) and k.stride(-1) == 1 and v.stride(-1) == 1):
        out_q = q.new_empty((b, n, h, d))
        out_k = k.new_empty((b, n, h, d))
        out_v = v.new_empty((b, n, h, d))
        if v_start > 0:
            out_q[:, :v_start].copy_(q[:, :v_start])
            out_k[:, :v_start].copy_(k[:, :v_start])
            out_v[:, :v_start].copy_(v[:, :v_start])
        rem = n - v_start
        if rem > 0:
            oq_s, ok_s, ov_s = out_q[:, v_start:], out_k[:, v_start:], out_v[:, v_start:]
            _gather_qkv_kernel[(rem, b * h)](
                q, k, v, src_s, oq_s, ok_s, ov_s,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                src_s.stride(0), src_s.stride(1),
                oq_s.stride(0), oq_s.stride(1), oq_s.stride(2),
                rem, h, BLOCK_D=d)
        return out_q, out_k, out_v
    if dead is not None and b * h <= 64:
        src_c = src_s.clamp_min(0)
        out_q = q.new_empty((b, n, h, d))
        out_k = k.new_empty((b, n, h, d))
        out_v = v.new_empty((b, n, h, d))
        if v_start > 0:
            out_q[:, :v_start].copy_(q[:, :v_start])
            out_k[:, :v_start].copy_(k[:, :v_start])
            out_v[:, :v_start].copy_(v[:, :v_start])
        for bi in range(b):
            qb, kb, vb = q[bi], k[bi], v[bi]
            oq, ok, ov = out_q[bi, v_start:], out_k[bi, v_start:], out_v[bi, v_start:]
            for hi in range(h):
                idx = src_c[bi, hi]
                oq[:, hi, :] = qb[:, hi, :].index_select(0, idx)
                ok[:, hi, :] = kb[:, hi, :].index_select(0, idx)
                ov[:, hi, :] = vb[:, hi, :].index_select(0, idx)
        lo, hi_ = dead
        if hi_ > lo:
            out_q[:, lo:hi_] = 0
            out_k[:, lo:hi_] = 0
            out_v[:, lo:hi_] = 0
        return out_q, out_k, out_v
    if suffix:
        rem = n - v_start
        index = src_s.clamp_min(0).long().transpose(1, 2).unsqueeze(-1).expand(b, rem, h, d)
        out = tuple(tensor.new_empty((b, n, h, d)) for tensor in (q, k, v))
        for dst, tensor in zip(out, (q, k, v)):
            if v_start > 0:
                dst[:, :v_start].copy_(tensor[:, :v_start])
            dst[:, v_start:].copy_(tensor.gather(1, index))
        if dead is not None:
            for dst in out:
                dst[:, dead[0]:dead[1]] = 0
        else:
            pad = (src_s < 0).transpose(1, 2).unsqueeze(-1)
            for dst in out:
                dst[:, v_start:].masked_fill_(pad, 0)
        return out
    index = src.clamp_min(0).long().transpose(1, 2).unsqueeze(-1).expand(b, n, h, d)
    if dead is not None:
        out = tuple(tensor.gather(1, index) for tensor in (q, k, v))
        for tensor in out:
            tensor[:, dead[0]:dead[1]] = 0
        return out
    pad = (src < 0).transpose(1, 2).unsqueeze(-1)
    out = tuple(tensor.gather(1, index) for tensor in (q, k, v))
    for tensor in out:
        tensor.masked_fill_(pad, 0)
    return out


def scatter_heads(out, inv, video_start=None, suffix=False):
    """Plan-order ``(B, n, H, D)`` output back to packed rows.

    Copies the shared ``0..video_start`` conditioning prefix in one slice and
    uses a single fused Triton kernel on CUDA (or per-head ``index_select`` on
    CPU) for the reblocked suffix. When ``suffix=True``, ``inv`` holds only
    packed rows ``video_start..t``.
    """
    b, h, inv_len = inv.shape
    d = out.shape[-1]
    v_start = 0 if video_start is None else max(0, min(int(video_start), out.shape[1]))
    if suffix:
        t = v_start + inv_len
        inv_s = inv
    else:
        t = inv_len
        v_start = min(v_start, t)
        inv_s = inv[:, :, v_start:]
    if _can_use_triton_perm(out, inv_s, d):
        packed = out.new_empty((b, t, h, d))
        if v_start > 0:
            packed[:, :v_start].copy_(out[:, :v_start])
        rem = t - v_start
        if rem > 0:
            pk_s = packed[:, v_start:]
            _scatter_out_kernel[(rem, b * h)](
                out, inv_s, pk_s,
                out.stride(0), out.stride(1), out.stride(2),
                inv_s.stride(0), inv_s.stride(1),
                pk_s.stride(0), pk_s.stride(1), pk_s.stride(2),
                rem, h, BLOCK_D=d)
        return packed
    if b * h <= 64:
        packed = out.new_empty((b, t, h, d))
        if v_start > 0:
            packed[:, :v_start].copy_(out[:, :v_start])
        for bi in range(b):
            ob, pb = out[bi], packed[bi, v_start:]
            for hi in range(h):
                pb[:, hi, :] = ob[:, hi, :].index_select(0, inv_s[bi, hi])
        return packed
    if suffix:
        rem = t - v_start
        packed = out.new_empty((b, t, h, d))
        if v_start > 0:
            packed[:, :v_start].copy_(out[:, :v_start])
        packed[:, v_start:].copy_(
            out.gather(1, inv_s.long().transpose(1, 2).unsqueeze(-1).expand(b, rem, h, d)))
        return packed
    return out.gather(1, inv.long().transpose(1, 2).unsqueeze(-1).expand(b, t, h, d))


# ---------------------------------------------------------------- reweighted tail

def block_summaries(q, k, v, n_prefix, scale, head_chunk=HEAD_CHUNK):
    """Anchor-reweighted summaries of every video key block.

    Returns ``k_bar``, ``v_bar`` ``(B, H, NV, D)`` and ``log_mass`` ``(B, H, NV)``,
    all float32. The anchor is the float32 mean video query of each head.
    """
    b, n, h, d = k.shape
    v0 = n_prefix * BLOCK
    nv = (n - v0) // BLOCK
    k_bar = k.new_empty((b, h, nv, d), dtype=torch.float32)
    v_bar = torch.empty_like(k_bar)
    log_mass = k.new_empty((b, h, nv), dtype=torch.float32)
    low_prec = q.dtype in (torch.bfloat16, torch.float16)
    for h0 in range(0, h, head_chunk):
        h1 = min(h, h0 + head_chunk)
        anchor = q[:, v0:, h0:h1].mean(1, dtype=torch.float32)
        kb = k[:, v0:, h0:h1].float().view(b, nv, BLOCK, h1 - h0, d)
        z = torch.einsum("bnjhd,bhd->bhnj", kb, anchor) * scale
        p = torch.softmax(z, -1)
        kbar = torch.einsum("bhnj,bnjhd->bhnd", p, kb)
        del kb
        vb = v[:, v0:, h0:h1].float().view(b, nv, BLOCK, h1 - h0, d)
        v_bar[:, h0:h1] = torch.einsum("bhnj,bnjhd->bhnd", p, vb)
        del vb, p
        k_bar[:, h0:h1] = kbar
        kbar_shift = kbar.to(dtype=q.dtype).float() if low_prec else kbar
        log_mass[:, h0:h1] = (torch.logsumexp(z, -1)
                              - torch.einsum("bhnd,bhd->bhn", kbar_shift, anchor) * scale)
    return k_bar, v_bar, log_mass


def select_blocks(q, k_bar, log_mass, n_prefix, ratio, scale):
    """``(B, H, NQ, NV)`` exact video key blocks per query tile: the top
    ``ratio`` by mass-corrected summary score, plus the +-1 band. Prefix query
    tiles keep every block (dense rows)."""
    b, n, h, d = q.shape
    nq, nv = n // BLOCK, k_bar.shape[2]
    q_mean = q.view(b, nq, BLOCK, h, d).mean(2, dtype=torch.float32)
    score = torch.einsum("bqhd,bhnd->bhqn", q_mean, k_bar) * scale + log_mass.unsqueeze(2)
    keep = min(nv, max(1, round(ratio * nv)))
    sel = torch.zeros(score.shape, dtype=torch.bool, device=q.device)
    sel.scatter_(-1, score.topk(keep, dim=-1).indices, True)
    qi = torch.arange(nq, device=q.device).view(-1, 1)
    kj = torch.arange(nv, device=q.device).view(1, -1) + n_prefix
    sel |= ((qi - kj).abs() <= 1)
    sel[:, :, :n_prefix] = True
    return sel


def reweighted_reference(q, k, v, live, n_prefix, sel, k_bar, v_bar, log_mass, scale):
    """Materialised exact + summary softmax. O(n^2): CPU tests and small shapes."""
    v0 = n_prefix * BLOCK
    qh, kh, vh = (t.float().permute(0, 2, 1, 3) for t in (q, k, v))
    exact = torch.cat([sel.new_ones(sel.shape[:3] + (v0,)),
                       sel.repeat_interleave(BLOCK, -1)], -1) & live
    exact = exact.repeat_interleave(BLOCK, 2)
    s_tok = (qh @ kh.transpose(-1, -2) * scale).masked_fill(~exact, float("-inf"))
    s_sum = qh @ k_bar.transpose(-1, -2) * scale + log_mass.unsqueeze(2)
    s_sum = s_sum.masked_fill(sel.repeat_interleave(BLOCK, 2), float("-inf"))
    p = torch.softmax(torch.cat([s_tok, s_sum], -1), -1)
    out = p[..., :kh.shape[2]] @ vh + p[..., kh.shape[2]:] @ v_bar
    return out.permute(0, 2, 1, 3).to(q.dtype)


def _flex_kernel(device):
    global _FLEX
    from torch.nn.attention.flex_attention import flex_attention
    if device.type != "cuda":
        return flex_attention
    if _FLEX is None:
        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


def reweighted_flex(q, k, v, live, block_len, n_prefix, sel, k_bar, v_bar, log_mass, scale):
    """Same result as ``reweighted_reference`` as one block-sparse flex_attention
    call: selected 64-key tiles are full blocks, prefix tiles mask their pad
    rows, and the summaries ride as extra key rows with a log-mass score bias."""
    from torch.nn.attention.flex_attention import BlockMask
    b, n, h, d = q.shape
    nb, nv = n // BLOCK, k_bar.shape[2]
    ns = (nv + BLOCK - 1) // BLOCK
    pad = ns * BLOCK - nv
    dtype = q.dtype
    k_sum = F.pad(k_bar, (0, 0, 0, pad)).to(dtype)
    v_sum = F.pad(v_bar, (0, 0, 0, pad)).to(dtype)
    qh = q.transpose(1, 2)
    kh = torch.cat([k.transpose(1, 2), k_sum], 2)
    vh = torch.cat([v.transpose(1, 2), v_sum], 2)
    del k_sum, v_sum
    full = torch.zeros(b, h, nb, nb + ns, dtype=torch.bool, device=q.device)
    part = torch.zeros_like(full)
    whole = block_len[:n_prefix] == BLOCK
    full[..., :n_prefix] = whole
    part[..., :n_prefix] = ~whole
    full[..., n_prefix:nb] = sel
    part[..., nb:] = (torch.arange(nb, device=q.device) >= n_prefix).view(-1, 1)

    def table(mask):
        return (mask.sum(-1, dtype=torch.int32),
                torch.argsort((~mask).to(torch.int8), dim=-1, stable=True).to(torch.int32))

    log_mass = log_mass.contiguous()

    def mask_mod(bi, hi, q_idx, kv_idx):
        # The block tables already skip unselected tiles; the full predicate is
        # still spelled out so partial blocks and unfused fallbacks agree.
        qb = q_idx // BLOCK
        j = (kv_idx - n).clamp(0, nv - 1)
        summary = (kv_idx - n < nv) & ~sel[bi, hi, qb, j]
        key = kv_idx.clamp(max=n - 1)
        tile = (key // BLOCK - n_prefix).clamp(0, nv - 1)
        exact = live[key] & ((key < n_prefix * BLOCK) | sel[bi, hi, qb, tile])
        return torch.where(kv_idx >= n, summary, exact)

    def score_mod(score, bi, hi, q_idx, kv_idx):
        j = (kv_idx - n).clamp(0, nv - 1)
        return torch.where(kv_idx >= n, score + log_mass[bi, hi, j], score)

    kv_num, kv_idx = table(part)
    full_num, full_idx = table(full)
    mask = BlockMask.from_kv_blocks(kv_num, kv_idx, full_num, full_idx, BLOCK_SIZE=BLOCK,
                                    mask_mod=mask_mod, seq_lengths=(n, n + ns * BLOCK))
    options = {"BLOCK_M": BLOCK, "BLOCK_N": BLOCK} if q.device.type == "cuda" else None
    out = _flex_kernel(q.device)(qh, kh, vh, score_mod=score_mod, block_mask=mask,
                                 scale=scale, kernel_options=options)
    return out.transpose(1, 2)


def reweighted_attention(q, k, v, plan, ratio, scale=None):
    """Reblocked top-k with reweighted tail on plan-order ``(B, n, H, D)`` q/k/v."""
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    n_prefix = plan["n_prefix"]
    k_bar, v_bar, log_mass = block_summaries(q, k, v, n_prefix, scale)
    sel = select_blocks(q, k_bar, log_mass, n_prefix, ratio, scale)
    return reweighted_flex(q, k, v, plan["live"], plan["block_len"], n_prefix, sel,
                           k_bar, v_bar, log_mass, scale)


__all__ = ["SUMMARIES", "video_span", "video_grid", "hilbert_order_3d",
           "hilbert_midpoint_indices", "build_reblock_plan", "gather_heads", "scatter_heads",
           "block_summaries", "select_blocks", "reweighted_reference", "reweighted_flex",
           "reweighted_attention"]
