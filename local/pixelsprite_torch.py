import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.h = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward_seq(self, x, kc, vc, pos):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        kc[:, :, pos:pos + t] = k
        vc[:, :, pos:pos + t] = v
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))

    def forward_step(self, x, kc, vc, pos_t, attn_mask):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        kc.index_copy_(2, pos_t, k)
        vc.index_copy_(2, pos_t, v)
        a = F.scaled_dot_product_attention(q, kc, vc, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class CanvasGPT2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        d = m["d_model"]
        kc = m["n_colors"]
        self.d_model = d
        self.n_colors = kc
        self.n_layers = m["n_layers"]
        self.n_heads = m["n_heads"]
        self.max_size = m["max_size"]
        self.sizes = m["sizes"]
        self.EMPTY = kc
        self.BOS = kc + 2

        self.cond_proj = nn.Linear(m["text_dim"], d)
        self.null_cond = nn.Parameter(torch.zeros(d))
        self.size_emb = nn.Embedding(len(self.sizes), d)
        self.mask_proj = nn.Linear(self.max_size, d)
        self.tok = nn.Embedding(kc + 3, d)
        self.row = nn.Embedding(self.max_size, d)
        self.col = nn.Embedding(self.max_size, d)
        self.edge = nn.Embedding(4, d)
        self.kind = nn.Embedding(5, d)
        self.blocks = nn.ModuleList(Block(d, m["n_heads"], m["d_ff"]) for _ in range(m["n_layers"]))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, kc + 1)


class TorchSpriteRunner:
    def __init__(self, ps_dir: Path):
        cfg = json.loads((ps_dir / "config.json").read_text(encoding="utf-8"))
        pal = json.loads((ps_dir / "palette.json").read_text(encoding="utf-8"))["colors"]
        self.palette = np.array(pal, dtype=np.uint8)

        self.device = torch.device("cuda")
        self.dtype = torch.float16
        model = CanvasGPT2(cfg)
        sd = load_file(str(ps_dir / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.graphs = {}

    def _get_graph(self, b: int, s_canvas: int):
        key = (b, s_canvas)
        if key in self.graphs:
            return self.graphs[key]

        m = self.model
        max_len = 2 + s_canvas + s_canvas * s_canvas
        hd = m.d_model // m.n_heads
        kv_cache = [
            (
                torch.zeros(b, m.n_heads, max_len, hd, device=self.device, dtype=self.dtype),
                torch.zeros(b, m.n_heads, max_len, hd, device=self.device, dtype=self.dtype),
            )
            for _ in range(m.n_layers)
        ]
        x_in = torch.zeros(b, 1, m.d_model, device=self.device, dtype=self.dtype)
        pos_t = torch.zeros(1, device=self.device, dtype=torch.long)
        attn_mask = torch.zeros(1, 1, 1, max_len, device=self.device, dtype=self.dtype)
        logits_out = torch.zeros(b, m.n_colors + 1, device=self.device, dtype=self.dtype)

        def run_step():
            x = x_in
            for blk, (kc, vc) in zip(m.blocks, kv_cache):
                x = blk.forward_step(x, kc, vc, pos_t, attn_mask)
            logits_out.copy_(m.head(m.ln(x[:, -1])))

        # warmup before graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                run_step()
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_step()

        entry = {
            "graph": g,
            "kv_cache": kv_cache,
            "x_in": x_in,
            "pos_t": pos_t,
            "attn_mask": attn_mask,
            "logits_out": logits_out,
            "max_len": max_len,
        }
        self.graphs[key] = entry
        return entry

    @torch.inference_mode()
    def generate(self, vec_np: np.ndarray, size: int, fast: bool, seed: int) -> np.ndarray:
        m = self.model
        s_canvas = 32 if size == 24 else size
        w = size
        offset = (s_canvas - w) // 2
        n_pix = s_canvas * s_canvas
        b = 1 if fast else 2

        gdata = self._get_graph(b, s_canvas)
        kv_cache = gdata["kv_cache"]
        attn_mask = gdata["attn_mask"]
        attn_mask.fill_(float("-inf"))

        vec_t = torch.from_numpy(vec_np).to(device=self.device, dtype=self.dtype).unsqueeze(0)
        cond = m.cond_proj(vec_t)
        if not fast:
            cond = torch.cat([cond, m.null_cond.unsqueeze(0)], dim=0)

        # build 2 + s_canvas + 1 prefix
        k_emb = m.kind.weight
        s_tok = (m.size_emb.weight[m.sizes.index(s_canvas)] + k_emb[2]).expand(b, -1)
        rows = torch.arange(s_canvas, device=self.device)
        rtok = (m.mask_proj.bias + m.row(rows) + k_emb[4]).unsqueeze(0).expand(b, -1, -1)
        bos_tok = (m.tok.weight[m.BOS] + m.row.weight[0] + m.col.weight[0] + m.edge.weight[3] + k_emb[0]).view(1, 1, -1).expand(b, -1, -1)
        x0 = torch.cat([(cond + k_emb[1]).unsqueeze(1), s_tok.unsqueeze(1), rtok, bos_tok], dim=1)

        t0_len = x0.shape[1]
        x = x0
        for blk, (kc, vc) in zip(m.blocks, kv_cache):
            x = blk.forward_seq(x, kc, vc, 0)
        logits = m.head(m.ln(x[:, -1])).float()

        attn_mask[:, :, :, :t0_len] = 0.0
        pos = t0_len

        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed or 12345)

        k_colors = m.n_colors
        out_tokens = torch.full((n_pix,), -1, dtype=torch.int32, device=self.device)

        # precompute spatial embeddings on gpu for all pixels
        pix_ids = torch.arange(n_pix, device=self.device)
        pix_r = pix_ids // s_canvas
        pix_c = pix_ids % s_canvas
        spatial_all = m.row(pix_r) + m.col(pix_c) + m.edge.weight[3] + k_emb[0]

        yy = pix_r
        xx = pix_c
        in_win = (yy >= offset) & (yy < offset + w) & (xx >= offset) & (xx < offset + w)
        in_win_list = in_win.tolist()

        x_in = gdata["x_in"]
        pos_t = gdata["pos_t"]
        logits_out = gdata["logits_out"]
        graph = gdata["graph"]

        for p_idx in range(n_pix):
            if in_win_list[p_idx]:
                if fast:
                    lc = logits[0]
                    p_empty = torch.softmax(lc, dim=-1)[k_colors]
                    probs = torch.softmax(lc[:k_colors], dim=-1)
                else:
                    lc = logits[0]
                    lu = logits[1]
                    pc = torch.log_softmax(lc, dim=-1)[k_colors]
                    pu = torch.log_softmax(lu, dim=-1)[k_colors]
                    sc = pc - torch.log1p(-torch.clamp(pc.exp(), max=1.0 - 1e-6))
                    su = pu - torch.log1p(-torch.clamp(pu.exp(), max=1.0 - 1e-6))
                    p_empty = torch.sigmoid(su + 1.0 * (sc - su))

                    lsc = torch.log_softmax(lc[:k_colors], dim=-1)
                    lsu = torch.log_softmax(lu[:k_colors], dim=-1)
                    probs = torch.softmax(lsu + 2.0 * (lsc - lsu), dim=-1)

                if torch.rand((), device=self.device, generator=gen) < p_empty:
                    prev_tok = m.EMPTY
                else:
                    tok = torch.multinomial(probs, 1, generator=gen)[0]
                    out_tokens[p_idx] = tok.to(torch.int32)
                    prev_tok = tok
            else:
                prev_tok = m.EMPTY

            if p_idx + 1 < n_pix:
                tok_emb = m.tok.weight[prev_tok] + spatial_all[p_idx + 1]
                x_in.copy_(tok_emb.view(1, 1, -1).expand(b, 1, -1))
                pos_t.fill_(pos)
                attn_mask[:, :, :, pos] = 0.0
                graph.replay()
                logits = logits_out.float()
                pos += 1

        out_np = out_tokens.cpu().numpy()
        if w != s_canvas:
            out_np = out_np.reshape(s_canvas, s_canvas)[offset:offset + w, offset:offset + w].reshape(-1)
        rgba = np.zeros((w * w, 4), dtype=np.uint8)
        mask = out_np >= 0
        rgba[mask, :3] = self.palette[out_np[mask]]
        rgba[mask, 3] = 255
        return rgba.reshape(w, w, 4)
