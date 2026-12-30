import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertConfig
from layer import H_TransformerEncoder


class SL_GAT(nn.Module):
    def __init__(self, args):
        super().__init__()
        in_dim = args.bert_hidden_dim + args.hidden_dim
        self.args = args

        self.intra_context_module = Intra_context(args)

        if args.plus_AA:
            self.inter_context_module = Inter_context(args)

        n_freeze = getattr(args, 'freeze_bert_layers', 0)
        if n_freeze > 0:
            n_params = 0
            for layer in self.intra_context_module.context_encoder.encoder.layer[:n_freeze]:
                for p in layer.parameters():
                    p.requires_grad = False
                    n_params += p.numel()
            print('[freeze] froze %d parameters in BERT encoder layers 0..%d'
                  % (n_params, n_freeze - 1))

        if getattr(args, 'use_prompt_feature', False):
            in_dim += args.prompt_emb_dim
            self.prompt_emb = nn.Embedding(3, args.prompt_emb_dim)
            n_fields = len(getattr(args, 'llm_field_names', []))
            if getattr(args, 'prompt_field_vec', False) and n_fields > 0:
                in_dim += args.prompt_emb_dim
                self.field_proj = nn.Linear(3 * n_fields, args.prompt_emb_dim)

        if getattr(args, 'sent_span', False):
            in_dim += args.hidden_dim
            self.sent_span_scale = args.hidden_dim ** 0.5

        if getattr(args, 'prompt_judge', False):
            self.prompt_judge = nn.Linear(args.bert_hidden_dim + args.hidden_dim, 1)
            nn.init.constant_(self.prompt_judge.bias, 1.386)

        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(in_dim, args.num_class)

        if getattr(args, 'llm_mtl_weight', 0.0) > 0:
            self.llm_aux_head = nn.Linear(in_dim, args.num_class)

    def forward(self, inputs):
        length, bert_length, word_mapback, \
        adj, aa_graph, aa_graph_length, \
        map_AS, map_AS_idx, \
        bert_sequence, bert_segments_ids, \
        aspect_indi, \
        con_spans, \
        map_AA, map_AA_idx,\
        aa_choice_inner_bert, aa_choice_inner_bert_length, sub_matrix, sub_related, \
        prompt_id, prompt_vec, aa_pair_idx, prompt_correct, aa_pair_rel = inputs
        pooler_features = []

        Intra_context_input = (length[map_AS], bert_length[map_AS], word_mapback[map_AS], aspect_indi, bert_sequence, bert_segments_ids, adj[map_AS], con_spans, sub_matrix, sub_related, prompt_id)

        Intra_context_output, pooler_features = self.intra_context_module(Intra_context_input)

        aa_rel_logit = None
        if self.args.plus_AA and map_AA.numel():
            Inter_context_input = (aa_choice_inner_bert, aa_choice_inner_bert_length,
                                    map_AA, map_AA_idx, map_AS, map_AS_idx,
                                        aa_graph_length, aa_graph, aa_pair_idx, aa_pair_rel)
            hiddens, aa_rel_logit = self.inter_context_module(as_features = Intra_context_output,
                                                              inputs = Inter_context_input,
                                                              context_encoder = self.intra_context_module.context_encoder if self.args.borrow_encoder else None)

        else:
            hiddens = Intra_context_output

        judge_logit = None
        if getattr(self.args, 'use_prompt_feature', False):
            parts = [hiddens]
            if hasattr(self, 'prompt_judge'):
                judge_logit = self.prompt_judge(hiddens)
                gate = torch.sigmoid(judge_logit)
                parts.append(gate * self.prompt_emb(prompt_id))
            else:
                parts.append(self.prompt_emb(prompt_id))
            if hasattr(self, 'field_proj'):
                parts.append(self.field_proj(prompt_vec))
            hiddens = torch.cat(parts, dim=-1)

        logits = self.classifier(self.dropout(hiddens))

        self.last_main_hiddens = hiddens
        self.last_aux_logit = None
        if hasattr(self, 'llm_aux_head'):
            self.last_aux_logit = self.llm_aux_head(self.dropout(hiddens))

        self.last_logits_A = None
        self.last_intervened_idx = None
        if getattr(self.args, 'attr_loss', False) and self.intra_context_module.intervened_features is not None:
            f_A = self.intra_context_module.intervened_features
            idxA = torch.LongTensor(self.intra_context_module.intervened_idx).to(f_A.device)
            hiddens_A = f_A
            if getattr(self.args, 'use_prompt_feature', False):
                parts_A = [hiddens_A]
                if hasattr(self, 'prompt_judge') and judge_logit is not None:
                    parts_A.append(torch.sigmoid(judge_logit[idxA]) * self.prompt_emb(prompt_id[idxA]))
                else:
                    parts_A.append(self.prompt_emb(prompt_id[idxA]))
                if hasattr(self, 'field_proj'):
                    parts_A.append(self.field_proj(prompt_vec[idxA]))
                hiddens_A = torch.cat(parts_A, dim=-1)
            self.last_logits_A = self.classifier(self.dropout(hiddens_A))
            self.last_intervened_idx = self.intra_context_module.intervened_idx
            self.intra_context_module.intervened_features = None
            self.intra_context_module.intervened_idx = None

        return logits, pooler_features, judge_logit, aa_rel_logit


class Intra_context(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args

        bert_config = BertConfig.from_pretrained(self.args.bert_path)
        bert_config.output_hidden_states = True
        bert_config.num_labels = 3

        self.layer_drop = nn.Dropout(args.layer_dropout)
        self.context_encoder = BertModel.from_pretrained(self.args.bert_path, config=bert_config)
        self.dense = nn.Linear(args.bert_hidden_dim, args.hidden_dim)
        _raga_on = bool(getattr(args, 'raga', False))
        self.raga_on = _raga_on
        self.raga_type_list = ([t for t in getattr(args, 'raga_types', 'con,dep,self').split(',') if t]
                               if _raga_on else [])
        self.raga_bias_on = bool(_raga_on and getattr(args, 'raga_bias', False))
        self.raga_dist_on = bool(self.raga_bias_on and not getattr(args, 'raga_no_dist', False))
        self.raga_self_loop_on = bool(_raga_on and getattr(args, 'raga_self_loop', False)
                                      and not getattr(args, 'raga_no_self_loop', False))
        self.graph_encoder = H_TransformerEncoder(
            d_model = args.hidden_dim,
            nhead = getattr(args, 'syntactic_attn_head', 0) or args.attn_head,
            num_encoder_layers = args.num_encoder_layer,
            inner_encoder_layers = args.max_num_spans,
            dropout = args.layer_dropout,
            dim_feedforward = args.bert_hidden_dim,
            activation = 'relu',
            layer_norm_eps = 1e-5,
            gat_edge_weight = getattr(args, 'gat_edge_weight', False),
            gat_fix_norm = getattr(args, 'gat_fix_norm', False),
            raga_types = len(self.raga_type_list) if self.raga_bias_on else 0,
            raga_dist = self.raga_dist_on,
            raga_self_loop = self.raga_self_loop_on
        )

        self.graph_gate = nn.Sequential(
            nn.Linear(args.hidden_dim * 2, args.hidden_dim),
            nn.Sigmoid()
        )
        nn.init.constant_(self.graph_gate[0].bias, 0.5)

        self.intervention = None
        self.intervened_features = None
        self.intervened_features_pre = None
        self.intervened_idx = None
        self.soft_prompt_pos = getattr(args, 'soft_prompt_pos', 0)
        if getattr(args, 'soft_prompt', False):
            self.prompt_prefix = getattr(args, 'soft_prompt_len', 2) if self.soft_prompt_pos == 0 else 0
        else:
            self.prompt_prefix = 1 if getattr(args, 'prompt_position', 0) == 2 else 0
        self.token_prefix = 0 if getattr(args, 'soft_prompt', False) else \
            (1 if getattr(args, 'prompt_position', 0) == 2 else 0)

        if getattr(args, 'soft_prompt', False):
            self.soft_prompt_len = getattr(args, 'soft_prompt_len', 2)
            self.soft_prompt_proj = nn.Linear(3, self.soft_prompt_len * args.bert_hidden_dim)
            nn.init.normal_(self.soft_prompt_proj.weight, std=0.02)
            nn.init.zeros_(self.soft_prompt_proj.bias)

        if getattr(args, 'attr_loss', False) and getattr(args, 'mask_token_id', None) is None:
            print('[!!WARN!!] attr_loss is enabled but args.mask_token_id is not set, '
                  'the BERT-level attr branch will be skipped '
                  '(please sync the latest snippet.py/train.py or pass --mask_token_id explicitly)')

        if getattr(args, 'attr_loss', False):
            try:
                self.context_encoder.gradient_checkpointing_enable()
                print('[attr] BERT gradient checkpointing enabled '
                      '(the peak memory of the double forward drops a lot)')
            except Exception as e:
                print('[attr][WARN] failed to enable gradient checkpointing: %s' % e)

    def save_attention_weights_and_inputs(self, attentions, input_sequences, weights_file_path, inputs_file_path):
        sample_attention_weights = []
        for layer_attention in attentions:
            sample_attention_weights_layer = layer_attention[:12].detach().cpu().numpy()
            sample_attention_weights.append(sample_attention_weights_layer)
        np.save(weights_file_path, sample_attention_weights)

        sample_input_sequences = input_sequences[:12].cpu().numpy()
        np.save(inputs_file_path, sample_input_sequences)

    def _encode(self, seq_ids, seg_ids, prompt_id_sub):
        if not getattr(self.args, 'soft_prompt', False):
            return self.context_encoder(seq_ids, token_type_ids=seg_ids,
                                        output_attentions=getattr(self.args, 'save_attn', False))
        emb = self.context_encoder.embeddings
        B, T = seq_ids.shape
        k = self.soft_prompt_len
        if prompt_id_sub.dim() > 1:
            prompt_id_sub = prompt_id_sub.reshape(-1)
        if prompt_id_sub.numel() != B:
            if not hasattr(self, '_dbg_pid'):
                print('[soft_prompt][dbg] prompt_id numel=%d != B=%d shape=%s -> take first B / pad'
                      % (prompt_id_sub.numel(), B, tuple(prompt_id_sub.shape)))
                self._dbg_pid = True
            if prompt_id_sub.numel() == 0:
                prompt_id_sub = torch.full((B,), 2, dtype=torch.long, device=seq_ids.device)
            elif prompt_id_sub.numel() < B:
                rep = (B + prompt_id_sub.numel() - 1) // prompt_id_sub.numel()
                prompt_id_sub = prompt_id_sub.repeat(rep)[:B]
            else:
                prompt_id_sub = prompt_id_sub[:B]
        x = emb.word_embeddings(seq_ids)
        soft = self.soft_prompt_proj(F.one_hot(prompt_id_sub, 3).float())
        soft = soft.view(B, k, self.args.bert_hidden_dim).to(x.dtype)
        if self.soft_prompt_pos == 1:
            ar = torch.arange(T, device=seq_ids.device).unsqueeze(0)
            ins = (seg_ids * ar).max(dim=1).values
            has_seg1 = seg_ids.max(dim=1).values > 0
            ins = torch.where(has_seg1, ins, torch.full_like(ins, T))
            new_x, new_seg = [], []
            for b in range(B):
                p = int(ins[b].item())
                new_x.append(torch.cat([x[b, :p], soft[b], x[b, p:]], dim=0))
                one = torch.ones(k, dtype=seg_ids.dtype, device=seq_ids.device)
                new_seg.append(torch.cat([seg_ids[b, :p], one, seg_ids[b, p:]], dim=0))
            x = torch.stack(new_x, dim=0)
            tok_ids = torch.stack(new_seg, dim=0)
        else:
            x = torch.cat([x[:, :1], soft, x[:, 1:]], dim=1)
            soft_seg = torch.zeros((B, k), dtype=seg_ids.dtype, device=seg_ids.device)
            tok_ids = torch.cat([seg_ids[:, :1], soft_seg, seg_ids[:, 1:]], dim=1)
        pos_ids = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = x + emb.position_embeddings(pos_ids) + emb.token_type_embeddings(tok_ids)
        x = emb.dropout(emb.LayerNorm(x))
        return self.context_encoder(inputs_embeds=x,
                                    output_attentions=getattr(self.args, 'save_attn', False))

    def forward(self, inputs):

        length, bert_lengths, word_mapback, mask, bert_sequence, bert_segments_ids, adj, con_spans, sub_matrix, sub_related, prompt_id = inputs
        pooler_features = []

        bert_outputs = self._encode(bert_sequence, bert_segments_ids, prompt_id)

        bert_out, bert_pooler_out, attentions = bert_outputs.last_hidden_state, bert_outputs.pooler_output, bert_outputs.attentions

        bert_out = self.layer_drop(bert_out)

        if not self.training:
            pooler_features.append(bert_pooler_out.detach().cpu().numpy())

        if getattr(self.args, 'save_attn', False):
            self.save_attention_weights_and_inputs(attentions, bert_sequence, "attention_weights.npy", "input_texts.npy")

        bert_seq_indi = ~sequence_mask(bert_lengths).unsqueeze(dim=-1)
        bert_out = bert_out[:, 1 + self.prompt_prefix:max(bert_lengths) + 1 + self.prompt_prefix, :] * bert_seq_indi.float()
        word_mapback_one_hot = (F.one_hot(word_mapback).float() * bert_seq_indi.float()).transpose(1, 2)
        bert_out = torch.bmm(word_mapback_one_hot.float(), self.dense(bert_out))

        wnt = word_mapback_one_hot.sum(dim=-1)
        wnt.masked_fill_(wnt == 0, 1)
        bert_out = bert_out / wnt.unsqueeze(dim=-1)

        key_padding_mask = sequence_mask(length)

        B, N, L = con_spans.shape
        span_matrix = get_span_matrix_4D(con_spans.transpose(0, 1))
        _raga_con_levels = span_matrix.bool() if self.raga_on else None

        if self.args.con_dep_version == 'con_add_asg':
            sub_matrix = sub_matrix.unsqueeze(dim=0).repeat(N, 1, 1, 1)
            assert ((sub_matrix[0] != sub_matrix[1]).sum() == 0)
            span_matrix = (span_matrix + sub_matrix).bool()

        elif self.args.con_dep_version == 'con_dot_asg':
            sub_matrix = sub_matrix.unsqueeze(dim=0).repeat(N, 1, 1, 1)
            assert ((sub_matrix[0] != sub_matrix[1]).sum() == 0)
            span_matrix = (span_matrix * sub_matrix)

        elif self.args.con_dep_version == 'asg':
            sub_matrix = sub_matrix.unsqueeze(dim=0)
            span_matrix = sub_matrix.repeat(N, 1, 1, 1)
            span_matrix = span_matrix.bool()
            eye = torch.eye(span_matrix.size(-1), device=span_matrix.device).bool()
            span_matrix = span_matrix | eye.unsqueeze(0).unsqueeze(0)

        elif self.args.con_dep_version == 'con':
            pass

        elif self.args.con_dep_version == 'con_add_dep':
            adj_matrix = adj.unsqueeze(dim=0).repeat(N, 1, 1, 1)
            assert ((adj_matrix[0] != adj_matrix[1]).sum() == 0)
            span_matrix = (span_matrix + adj_matrix).bool()

        elif self.args.con_dep_version == 'wo_dep':
            pass

        elif self.args.con_dep_version == 'wo_con':
            adj_matrix = adj.unsqueeze(dim=0)
            span_matrix = adj_matrix.repeat(N, 1, 1, 1)

        elif self.args.con_dep_version == 'con_dot_dep':
            adj_matrix = adj.unsqueeze(dim=0).repeat(N, 1, 1, 1)
            assert ((adj_matrix[0] != adj_matrix[1]).sum() == 0)
            span_matrix = (span_matrix * adj_matrix).bool()

        if self.intervention is not None:
            inter = self.intervention
            self.intervention = None
            L_cur = span_matrix.size(-1)
            for (b, f, t, ev_pos) in inter:
                if b >= span_matrix.size(1):
                    continue
                f = max(f, 0)
                t = min(t, L_cur)
                for e in ev_pos:
                    if 0 <= e < L_cur:
                        span_matrix[:, b, f:t, e] = 0
                        span_matrix[:, b, e, f:t] = 0
                        if _raga_con_levels is not None:
                            _raga_con_levels[:, b, f:t, e] = False
                            _raga_con_levels[:, b, e, f:t] = False

        span_matrix = span_matrix.to(bert_out.device)
        type_masks = None
        if self.raga_bias_on and self.raga_type_list:
            _B, _L = span_matrix.size(1), span_matrix.size(-1)
            _adj = adj if adj.dim() == 3 else adj.reshape(_B, _L, _L)
            _cand = {
                'con': span_matrix.any(dim=0).bool(),
                'dep': _adj.bool(),
                'self': torch.eye(_L, device=span_matrix.device, dtype=torch.bool).unsqueeze(0).expand(_B, _L, _L),
            }
            type_masks = torch.stack([_cand[t] for t in self.raga_type_list], dim=0)

        edge_sets = None
        if self.raga_on and _raga_con_levels is not None \
                and self.args.con_dep_version == 'con_dot_dep':
            _B, _L = span_matrix.size(1), span_matrix.size(-1)
            _adj = adj if adj.dim() == 3 else adj.reshape(_B, _L, _L)
            edge_sets = {'con': _raga_con_levels.to(span_matrix.device),
                         'dep': _adj.bool().to(span_matrix.device)}
        use_sg = not getattr(self.args, 'no_syntactic_graph', False)
        if use_sg:
            graph_out = self.graph_encoder(bert_out,
                                           mask=span_matrix, src_key_padding_mask=key_padding_mask,
                                           type_masks=type_masks, edge_sets=edge_sets)
        else:
            graph_out = None

        asp_wn = mask.sum(dim=1).unsqueeze(-1)
        mask2 = mask.unsqueeze(-1).repeat(1, 1, self.args.hidden_dim)
        bert_enc_outputs = (bert_out * mask2).sum(dim=1) / asp_wn

        if use_sg:
            graph_enc_outputs = (graph_out * mask2).sum(dim=1) / asp_wn
            gate = self.graph_gate(torch.cat([bert_enc_outputs, graph_enc_outputs], dim=-1))
            self.last_gate = gate.detach()
            gated_graph = gate * graph_enc_outputs
            gated_bert = (1 - gate) * bert_enc_outputs
            as_features = torch.cat([gated_graph + gated_bert, bert_pooler_out], -1)
        else:
            self.last_gate = None
            as_features = torch.cat([bert_enc_outputs, bert_pooler_out], -1)

        self.intervened_features_pre = None
        self.intervened_idx = None
        if getattr(self.args, 'attr_loss', False) and getattr(self.args, 'mask_token_id', None) is not None:
            mask_id = self.args.mask_token_id
            sm = sub_matrix if sub_matrix.dim() == 3 else sub_matrix[0]
            inter = []
            masked_seq = bert_sequence.clone()
            for i in range(B):
                asp = mask[i].nonzero().squeeze(-1)
                if asp.numel() == 0:
                    continue
                f = int(asp.min().item())
                t = int(asp.max().item()) + 1
                ev = (sm[i, f:t, :].sum(dim=0) > 0).nonzero().squeeze(-1).tolist()
                ev = [e for e in ev if not (f <= e < t)]
                if ev:
                    inter.append(i)
                    for w in ev:
                        sub_pos = (word_mapback[i] == w).nonzero().squeeze(-1)
                        if sub_pos.numel():
                            masked_seq[i, sub_pos + 1 + self.token_prefix] = mask_id
            if inter:
                idx_t = torch.LongTensor(inter).to(bert_out.device)
                bl_sub = bert_lengths[idx_t]
                sub_max = int(bl_sub.max().item())
                masked_sub = masked_seq[idx_t][:, :sub_max + 1 + self.token_prefix]
                seg_sub = bert_segments_ids[idx_t][:, :sub_max + 1 + self.token_prefix]
                kp_sub = key_padding_mask[idx_t]
                mask_sub = mask[idx_t]

                bert_A = self._encode(masked_sub, seg_sub, prompt_id[idx_t])
                bert_out_A, bert_pooler_A = bert_A.last_hidden_state, bert_A.pooler_output
                bert_out_A = self.layer_drop(bert_out_A)
                bert_seq_indi_A = ~sequence_mask(bl_sub).unsqueeze(dim=-1)
                bert_out_A = bert_out_A[:, 1 + self.prompt_prefix:sub_max + 1 + self.prompt_prefix, :] * bert_seq_indi_A.float()
                wmb_A = (F.one_hot(word_mapback[idx_t], num_classes=L).float()[:, :sub_max]
                         * bert_seq_indi_A.float()).transpose(1, 2)
                bert_out_A = torch.bmm(wmb_A.float(), self.dense(bert_out_A))
                wnt_A = wmb_A.sum(dim=-1)
                wnt_A.masked_fill_(wnt_A == 0, 1)
                bert_out_A = bert_out_A / wnt_A.unsqueeze(dim=-1)
                _edge_sets_sub = None
                if edge_sets is not None:
                    _edge_sets_sub = {'con': edge_sets['con'][:, idx_t],
                                      'dep': edge_sets['dep'][idx_t]}
                graph_out_A = self.graph_encoder(bert_out_A, mask=span_matrix[:, idx_t],
                                                 src_key_padding_mask=kp_sub,
                                                 edge_sets=_edge_sets_sub)
                asp_wn_sub = mask_sub.sum(dim=1).unsqueeze(-1)
                mask2_sub = mask_sub.unsqueeze(-1).repeat(1, 1, self.args.hidden_dim)
                bert_enc_A = (bert_out_A * mask2_sub).sum(dim=1) / asp_wn_sub
                graph_enc_A = (graph_out_A * mask2_sub).sum(dim=1) / asp_wn_sub
                gate_A = self.graph_gate(torch.cat([bert_enc_A, graph_enc_A], dim=-1))
                as_features_A = torch.cat(
                    [gate_A * graph_enc_A + (1 - gate_A) * bert_enc_A, bert_pooler_A], -1)
                self.intervened_features_pre = as_features_A
                self.intervened_idx = inter

        if getattr(self.args, 'sent_span', False):
            key_padding = sequence_mask(length).to(bert_out.device)
            related = (sub_related > 0).to(bert_out.device) & ~key_padding
            has_rel = related.any(dim=-1, keepdim=True)
            related = related | (~has_rel & ~key_padding & (mask.float() > 0))
            h_asp = (bert_out * mask.float().unsqueeze(-1)).sum(dim=1) / asp_wn.clamp(min=1)
            score = torch.bmm(h_asp.unsqueeze(1), bert_out.transpose(1, 2)) \
                / self.sent_span_scale
            score = score.masked_fill(~related.unsqueeze(1), float('-inf'))
            weights = torch.softmax(score, dim=-1)
            sent_ctx = torch.bmm(weights, bert_out).squeeze(1)
            as_features = torch.cat([as_features, sent_ctx], dim=-1)
            if self.intervened_features_pre is not None:
                self.intervened_features_pre = torch.cat(
                    [self.intervened_features_pre,
                     sent_ctx[torch.LongTensor(self.intervened_idx).to(sent_ctx.device)]], dim=-1)

        self.intervened_features = self.intervened_features_pre

        return as_features, pooler_features


class Inter_context(nn.Module):
    def __init__(self, args, sent_encoder=None):
        super().__init__()
        self.args = args
        in_dim = args.bert_hidden_dim + args.hidden_dim
        self.layer_drop = nn.Dropout(args.layer_dropout)
        if not args.borrow_encoder:
            self.sent_encoder = BertModel.from_pretrained(self.args.bert_path)
        self.dense = nn.Linear(args.bert_hidden_dim, args.hidden_dim)

        self.con_aspect_graph_encoder = H_TransformerEncoder(
                        d_model = in_dim,
                        nhead = args.attn_head,
                        num_encoder_layers = args.aspect_graph_num_layer,
                        inner_encoder_layers = args.aspect_graph_encoder_version,
                        dropout = args.layer_dropout,
                        dim_feedforward=args.hidden_dim,
                        activation = 'relu',
                        layer_norm_eps=1e-5,
                        gat_edge_weight = getattr(args, 'gat_edge_weight', False),
                        gat_fix_norm = getattr(args, 'gat_fix_norm', False)
                    )

        if getattr(args, 'aa_fusion_gate', False):
            self.aa_gate = nn.Sequential(
                nn.Linear(in_dim * 2, in_dim),
                nn.Sigmoid()
            )
            nn.init.constant_(self.aa_gate[0].bias, getattr(args, 'aa_gate_init', 0.0))

        if getattr(args, 'aa_attn_pool', False):
            self.aa_pool_q = nn.Linear(in_dim, args.hidden_dim)
            self.aa_pool_k = nn.Linear(args.hidden_dim, args.hidden_dim)

        if getattr(args, 'aa_rel_loss', False):
            self.aa_rel_head = nn.Linear(in_dim, 1)

    def forward(self, as_features, inputs, context_encoder=None):
        aa_choice_inner_bert, aa_choice_inner_bert_length, \
            map_AA, map_AA_idx, map_AS, map_AS_idx, \
                aa_graph_length, aa_graph, aa_pair_idx, aa_pair_rel = inputs

        need_change = (aa_graph_length[map_AS] > 1)

        inner_v_node, inner_v = self.forward_bert_inner( aa_choice_inner_bert,
                                                        aa_choice_inner_bert_length,
                                                        context_encoder)

        if getattr(self.args, 'aa_attn_pool', False):
            B = map_AS.max() + 1
            Lg = aa_graph.size(-1)
            F = torch.zeros((B, Lg, as_features.shape[-1]), device=as_features.device)
            F[map_AS, map_AS_idx] = as_features
            query = F[map_AA.unsqueeze(1).expand(-1, 2), aa_pair_idx].mean(dim=1)
            q = self.aa_pool_q(query).unsqueeze(1)
            k = self.aa_pool_k(inner_v_node)
            scores = torch.bmm(q, k.transpose(1, 2)) / (self.args.hidden_dim ** 0.5)
            key_padding_mask = sequence_mask(aa_choice_inner_bert_length).unsqueeze(1)
            scores = scores.masked_fill(key_padding_mask, float('-inf'))
            weights = torch.softmax(scores, dim=-1)
            pooled = torch.bmm(weights, inner_v_node).squeeze(1)
            rela_v_inner = torch.cat((pooled, inner_v), dim=-1)
        else:
            rela_v_inner = torch.cat((inner_v_node.sum(dim=1), inner_v), dim=-1)

        AA_features = self.con_aspect_graph(rela_v_inner,
                                            as_features,
                                            map_AA, map_AA_idx,
                                            map_AS, map_AS_idx,
                                            aa_graph_length, aa_graph)


        AA_features = AA_features * need_change.unsqueeze(dim=-1) + as_features * ~(need_change).unsqueeze(dim=-1)

        if getattr(self.args, 'aa_fusion_gate', False):
            gate = self.aa_gate(torch.cat([AA_features, as_features], dim=-1))
            _nc = need_change.unsqueeze(dim=-1)
            if getattr(self.args, 'aa_gate_mode', 'convex') == 'residual':
                fused_multi = as_features + gate * AA_features
            else:
                fused_multi = gate * AA_features + (1 - gate) * as_features
            fusion_features = _nc * fused_multi + (~_nc) * as_features
        else:
            fusion_features = AA_features + as_features * need_change.unsqueeze(dim=-1)

        rel_logit = None
        if getattr(self.args, 'aa_rel_loss', False):
            rel_logit = self.aa_rel_head(rela_v_inner).squeeze(-1)

        return fusion_features, rel_logit


    def forward_bert_inner(self, aa_choice_inner_bert, aa_choice_inner_bert_length, context_encoder = None):

        bert_outputs = self.sent_encoder(aa_choice_inner_bert) if context_encoder is None else context_encoder(aa_choice_inner_bert)
        bert_out, bert_pool_output = bert_outputs.last_hidden_state, bert_outputs.pooler_output
        bert_out = self.layer_drop(bert_out)
        bert_seq_indi = ~sequence_mask(aa_choice_inner_bert_length).unsqueeze(dim=-1)
        bert_out = bert_out[:, 1:max(aa_choice_inner_bert_length) + 1, :] * bert_seq_indi.float()

        inner_v_node = self.dense(bert_out)
        inner_v = bert_pool_output
        return inner_v_node, inner_v


    def con_aspect_graph(self,
                        rela_v,
                        as_features,
                        map_AA, map_AA_idx, map_AS, map_AS_idx,
                        aa_graph_length, aa_graph):
        B = map_AS.max() + 1
        L = map_AA_idx.max() + 1
        graph_input_features = torch.zeros((B, L, as_features.shape[-1]), device=as_features.device)

        graph_input_features[map_AA, map_AA_idx] = rela_v
        graph_input_features[map_AS, map_AS_idx] = as_features


        aa_graph_key_padding_mask = sequence_mask(aa_graph_length)

        if self.args.aspect_graph_encoder_version == 1:
            forward_ = self.con_aspect_graph_encoder(graph_input_features,
                                                    mask=aa_graph.unsqueeze(0),
                                                    src_key_padding_mask=aa_graph_key_padding_mask)

            backward_ = self.con_aspect_graph_encoder(graph_input_features,
                                                    mask=aa_graph.transpose(1, 2).unsqueeze(0),
                                                    src_key_padding_mask=aa_graph_key_padding_mask)
            mutual_influence = forward_ + backward_

        elif self.args.aspect_graph_encoder_version == 2:
            mutual_influence = self.con_aspect_graph_encoder(
                graph_input_features,
                mask = torch.cat((aa_graph.unsqueeze(dim=0), aa_graph.transpose(1,2).unsqueeze(dim=0)),dim=0),
                src_key_padding_mask = aa_graph_key_padding_mask
            )
        return mutual_influence[map_AS, map_AS_idx]


def sequence_mask(lengths, max_len=None):
    batch_size = lengths.numel()
    max_len = max_len or lengths.max()
    return torch.arange(0, max_len, device=lengths.device).type_as(lengths).unsqueeze(0).expand(
        batch_size, max_len
    ) >= (lengths.unsqueeze(1))


def get_span_matrix_4D(span_list, rm_loop=False, max_len=None):
    N, B, L = span_list.shape
    span = get_span_matrix_3D(span_list.contiguous().view(-1, L), rm_loop, max_len).contiguous().view(N, B, L, L)
    return span


def get_span_matrix_3D(span_list, rm_loop=False, max_len=None):
    origin_dim = len(span_list.shape)
    if origin_dim == 1:
        span_list = span_list.unsqueeze(dim=0)
    N, L = span_list.shape
    if max_len is not None:
        L = min(L, max_len)
        span_list = span_list[:, :L]

    span = span_list.unsqueeze(dim=-1).repeat(1, 1, L)
    span = span * (span.transpose(-1, -2) == span)
    if rm_loop:
        span = span * (~torch.eye(L).bool()).unsqueeze(dim=0).repeat(N, 1, 1)
        span = span.squeeze(dim=0) if origin_dim == 1 else span
    return span


def get_adj_matrix_4D(adj, rm_loop=False, max_len=None):
    N, B, L = adj.shape
    span = get_adj_matrix_3D(adj.contiguous().view(-1, L), rm_loop, max_len).contiguous().view(N, B, L, L)
    return span


def get_adj_matrix_3D(adj, rm_loop=False, max_len=None):
    origin_dim = len(adj.shape)
    if origin_dim == 1:
        adj = adj.unsqueeze(dim=0)
    N, L = adj.shape
    if max_len is not None:
        L = min(L, max_len)
        adj = adj[:, :L]

    aaa = adj.unsqueeze(dim=-1).repeat(1, 1, L)
    aaa = aaa * (aaa.transpose(-1, -2) == aaa)
    if rm_loop:
        aaa = aaa * (~torch.eye(L).bool()).unsqueeze(dim=0).repeat(N, 1, 1)
        aaa = aaa.squeeze(dim=0) if origin_dim == 1 else aaa
    return aaa

