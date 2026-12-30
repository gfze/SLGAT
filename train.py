import json
import sys
import os
import torch
import torch.nn as nn
import random
import numpy as np
import time
import logging

from sklearn import metrics
import torch.nn.functional as F

from transformers import BertTokenizer
from snippet import *
from model import SL_GAT

logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler(sys.stdout))


def label_smoothing_loss(logits, label, smoothing=0.0, num_class=3, weight=None, focal_gamma=0.0):
    if focal_gamma > 0:
        log_probs = F.log_softmax(logits, dim=-1)
        pt = log_probs.gather(1, label.unsqueeze(1)).squeeze(1).exp()
        focal = -((1.0 - pt) ** focal_gamma) * log_probs.gather(1, label.unsqueeze(1)).squeeze(1)
        if weight is not None:
            focal = focal * weight[label]
        return focal.mean()
    if smoothing <= 0:
        return F.cross_entropy(logits, label, weight=weight, reduction='mean')
    log_probs = F.log_softmax(logits, dim=-1)
    nll_loss = F.nll_loss(log_probs, label, weight=weight, reduction='mean')
    smooth_loss = -log_probs.mean(dim=-1).mean()
    return (1.0 - smoothing) * nll_loss + smoothing * smooth_loss


def supcon_loss(feats, label, tau=0.1):
    z = F.normalize(feats, dim=-1)
    sim = torch.matmul(z, z.t()) / tau
    n = z.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos_mask = (label.unsqueeze(0) == label.unsqueeze(1)) & ~eye
    sim = sim.masked_fill(eye, -1e4)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos_mask.sum(dim=1)
    valid = n_pos > 0
    if not valid.any():
        return None
    loss_i = -(log_prob * pos_mask.float()).sum(dim=1)[valid] / n_pos[valid].float()
    return loss_i.mean()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def print_memory_usage():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        max_allocated = torch.cuda.max_memory_allocated()
        max_reserved = torch.cuda.max_memory_reserved()

        print(f"Allocated: {allocated / (1024 ** 3):.2f} GB")
        print(f"Reserved: {reserved / (1024 ** 3):.2f} GB")
        print(f"Max Allocated: {max_allocated / (1024 ** 3):.2f} GB")
        print(f"Max Reserved: {max_reserved / (1024 ** 3):.2f} GB")
    else:
        print("CUDA is not available")


def evaluate(model, dataloader, args, vocab, show_results=False, results_path=None):
    predictions, labels = [], []
    pf = []
    gates, pc_list = [], []

    val_loss, val_acc = 0.0, 0.0

    for step, batch in enumerate(dataloader):
        model.eval()
        with torch.no_grad():
            batch = [b.to(args.device) for b in batch]
            inputs = batch[:-1]
            label = batch[-1]

            logits, pooler_features, judge_logit, _ = model(inputs)
            if isinstance(pooler_features, list):
                pooler_features = np.array(pooler_features)
            pf.append(pooler_features)
            loss = label_smoothing_loss(logits, label, smoothing=0.0, num_class=args.num_class)
            val_loss += loss.data

            predictions += np.argmax(logits.data.cpu().numpy(), axis=1).tolist()
            labels += label.data.cpu().numpy().tolist()

            if getattr(args, 'prompt_judge', False) and judge_logit is not None:
                gates += torch.sigmoid(judge_logit).squeeze(-1).cpu().numpy().tolist()
                pc_list += batch[-3].cpu().numpy().tolist()

    val_acc = metrics.accuracy_score(labels, predictions) * 100.0

    max_dim_1 = max(p.shape[1] for p in pf) if pf else 0

    pf_padded = []
    for p in pf:
        if p.shape[1] < max_dim_1:
            padding = [(0, 0)] * len(p.shape)
            padding[1] = (0, max_dim_1 - p.shape[1])
            p_padded = np.pad(p, padding, mode='constant', constant_values=0)
            pf_padded.append(p_padded)
        else:
            pf_padded.append(p)

    if pf_padded:
        pf = np.concatenate(pf_padded, axis=0)
        np.save('bert_pooler_features.npy', pf)
    else:
        print("No pooler features were collected.")

    np.save('labels.npy', labels)
    logits_np = logits.detach().cpu().numpy()
    np.save('logits.npy', logits_np)

    f1_score = metrics.f1_score(labels, predictions, average='macro')

    _intra = getattr(model, 'intra_context_module', None)
    _enc = getattr(_intra, 'graph_encoder', None)
    if getattr(_intra, 'raga_on', False) and hasattr(_enc, 'raga_bias'):
        _rb = list(_enc.raga_parameters()) if hasattr(_enc, 'raga_parameters') else []
        _frozen = bool(_rb) and not any(p.requires_grad for p in _rb)
        print('[raga] bias_on=%s types=%s dist=%s self_loop=%s warmup=%s frozen=%s bias=%s'
              % (getattr(_intra, 'raga_bias_on', None),
                 ','.join(getattr(_intra, 'raga_type_list', []) or ['-']),
                 getattr(_intra, 'raga_dist_on', None),
                 getattr(_intra, 'raga_self_loop_on', None),
                 getattr(args, 'raga_warmup', 0), _frozen, _enc.raga_bias()))

    if gates:
        gates = np.array(gates)
        pc = np.array(pc_list, dtype=np.float32)
        if len(gates) == len(pc) and set(pc.tolist()) == {0.0, 1.0}:
            g_corr = gates[pc == 1.0].mean() if (pc == 1.0).any() else float('nan')
            g_wrong = gates[pc == 0.0].mean() if (pc == 0.0).any() else float('nan')
            try:
                auc = metrics.roc_auc_score(pc, gates)
            except ValueError:
                auc = float('nan')
            print('[judge] gate mean on correct prompts=%.3f | gate mean on wrong prompts=%.3f | '
                  'AUC of gate versus prompt correctness=%.3f' % (g_corr, g_wrong, auc))
            if results_path is not None:
                gate_path = os.path.join(os.path.dirname(results_path), 'gate_analysis.json')
                with open(gate_path, 'w') as f:
                    json.dump({
                        'gate_mean_correct_prompt': float(g_corr),
                        'gate_mean_wrong_prompt': float(g_wrong),
                        'gate_auc_vs_prompt_correct': float(auc),
                        'n_samples': len(gates),
                        'gate': [float(x) for x in gates],
                        'prompt_correct': [int(x) for x in pc],
                    }, f)
                print('gate analysis saved ->', gate_path)

    if results_path is not None:
        os.makedirs(os.path.dirname(results_path), exist_ok=True)

        results = {
            "predictions": predictions,
            "labels": labels
        }

        with open(results_path, 'w') as f:
            json.dump(results, f)
        print(f"Results saved to {results_path}")

    if show_results:
        report = metrics.classification_report(labels, predictions, digits=4)
        confusion = metrics.confusion_matrix(labels, predictions)
        return val_loss / len(dataloader), val_acc, f1_score, report, confusion

    return val_loss / len(dataloader), val_acc, f1_score


def _raga_bias_parameters(model):
    intra = getattr(model, 'intra_context_module', None)
    enc = getattr(intra, 'graph_encoder', None)
    if enc is None or not hasattr(enc, 'raga_parameters'):
        return []
    return list(enc.raga_parameters())


def train(args, vocab, tokenizer, train_dataloader, valid_dataloader, test_dataloader, model, optimizer, scheduler=None):
    print("Training Set: {}".format(len(train_dataloader)))
    print("Valid Set: {}".format(len(valid_dataloader)))
    print("Test Set: {}".format(len(test_dataloader)))

    train_acc_history, train_loss_history = [0.0], [0.0]
    val_acc_history, val_history, val_f1_score_history = [0.0], [0.0], [0.0]

    in_test_epoch, in_test_acc, in_test_f1 = 0, 0.0, 0.0
    patience = 0

    cls_w = None
    if getattr(args, 'class_weight', None):
        cls_w = torch.FloatTensor(args.class_weight).to(args.device)
        print('[class_weight] class weighting enabled: %s' % (args.class_weight,))

    _raga_params = _raga_bias_parameters(model)
    _raga_warmup = int(getattr(args, 'raga_warmup', 0) or 0)
    _raga_unfrozen = (len(_raga_params) == 0) or _raga_warmup <= 0
    if _raga_params and _raga_warmup > 0:
        for _p in _raga_params:
            _p.requires_grad_(False)
        print('[raga] warm-up: the first %d epochs keep %d relation bias parameters frozen, '
              'which is bit-identical to --raga_bias off'
              % (_raga_warmup, len(_raga_params)))

    for epoch in range(1, args.num_epoch + 1):
        if not _raga_unfrozen and epoch > _raga_warmup:
            for _p in _raga_params:
                _p.requires_grad_(True)
            _raga_unfrozen = True
            print('[raga] warm-up finished: relation type and distance biases are trained '
                  'from epoch %d' % epoch)
        begin_time = time.time()

        print("Epoch {}".format(epoch) + "-" * 60)

        train_loss, train_acc, train_step = 0.0, 0.0, 0
        attr_loss_sum, attr_loss_cnt = 0.0, 0

        train_all_predict = 0
        train_all_correct = 0

        for i, batch in enumerate(train_dataloader):
            model.train()
            optimizer.zero_grad()

            batch = [b.to(args.device) for b in batch]
            inputs = batch[:-1]
            label = batch[-1]

            logits, _, judge_logit, aa_rel_logit = model(inputs)
            loss = label_smoothing_loss(logits, label, smoothing=args.label_smoothing,
                                        num_class=args.num_class, weight=cls_w,
                                        focal_gamma=getattr(args, 'focal_gamma', 0.0))
            if getattr(args, 'supcon_weight', 0.0) > 0:
                _h = getattr(model, 'last_main_hiddens', None)
                if _h is not None:
                    _sc = supcon_loss(_h, label, tau=getattr(args, 'supcon_temp', 0.1))
                    if _sc is not None:
                        loss = loss + args.supcon_weight * _sc
            if getattr(args, 'llm_distill_weight', 0.0) > 0:
                llm_lab = batch[-6].to(args.device).long()
                alpha = getattr(args, 'llm_distill_alpha', 0.5)
                tau = getattr(args, 'llm_distill_temp', 1.0)
                C = args.num_class
                soft = torch.full((logits.size(0), C), (1.0 - alpha) / (C - 1),
                                  device=logits.device)
                soft.scatter_(1, llm_lab.unsqueeze(1), alpha)
                distill = -(soft * F.log_softmax(logits / tau, dim=-1)).sum(dim=-1).mean() * (tau ** 2)
                loss = loss + args.llm_distill_weight * distill
            if getattr(args, 'llm_mtl_weight', 0.0) > 0 and getattr(model, 'last_aux_logit', None) is not None:
                llm_lab_aux = batch[-6].to(args.device).long()
                aux_loss = F.cross_entropy(model.last_aux_logit, llm_lab_aux,
                                           label_smoothing=args.label_smoothing)
                loss = loss + args.llm_mtl_weight * aux_loss
            if getattr(args, 'prompt_judge', False) and judge_logit is not None:
                prompt_correct = batch[-3].to(args.device)
                judge_loss = F.binary_cross_entropy_with_logits(
                    judge_logit.squeeze(-1), prompt_correct)
                loss = loss + args.judge_loss_weight * judge_loss
            if getattr(args, 'aa_rel_loss', False) and aa_rel_logit is not None:
                aa_pair_rel = batch[-2].to(args.device)
                rel_loss = F.binary_cross_entropy_with_logits(aa_rel_logit, aa_pair_rel)
                loss = loss + args.aa_rel_loss_weight * rel_loss
            if getattr(args, 'attr_loss', False) and getattr(model, 'last_logits_A', None) is not None:
                idx = model.last_intervened_idx
                if idx and len(idx) > 0:
                    idx_t = torch.LongTensor(idx).to(args.device)
                    p_gold = F.softmax(logits, dim=-1).gather(1, label.unsqueeze(1)).squeeze(1)[idx_t]
                    p_gold_A = F.softmax(model.last_logits_A, dim=-1).gather(
                        1, label[idx_t].unsqueeze(1)).squeeze(1)
                    attr_loss = F.relu(args.attr_margin - (p_gold - p_gold_A)).mean()
                    loss = loss + args.attr_loss_weight * attr_loss
                    attr_loss_sum += attr_loss.item()
                    attr_loss_cnt += 1
            loss.backward()

            fgm_eps = getattr(args, 'fgm_eps', 0.0)
            if fgm_eps > 0:
                emb = model.intra_context_module.context_encoder.embeddings.word_embeddings
                if emb.weight.grad is not None:
                    g = emb.weight.grad.clone()
                    gnorm = g.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    emb.weight.data.add_(fgm_eps * (g / gnorm))
                    torch.cuda.empty_cache()
                    _saved_attr = model.intra_context_module.args.attr_loss
                    model.intra_context_module.args.attr_loss = False
                    logits_f, _, _, _ = model(inputs)
                    model.intra_context_module.args.attr_loss = _saved_attr
                    loss_f = label_smoothing_loss(logits_f, label, smoothing=args.label_smoothing,
                                                  num_class=args.num_class, weight=cls_w)
                    loss_f.backward()
                    emb.weight.data.sub_(fgm_eps * (g / gnorm))

            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            train_loss += loss.item()
            corrects = (torch.max(logits, 1)[1].view(label.size()).data == label.data).sum()

            train_all_predict += label.size()[0]
            train_all_correct += corrects.item()

            train_step += 1
            if getattr(args, 'empty_cache_steps', 0) > 0 and train_step % args.empty_cache_steps == 0:
                torch.cuda.empty_cache()
            if train_step % args.log_step == 0:
                _attr_str = ''
                if attr_loss_cnt > 0:
                    _attr_str = ', attr_loss:{:.6f}'.format(attr_loss_sum / attr_loss_cnt)
                print('{}/{} train_loss:{:.6f}, train_acc:{:.4f}{}'.format(
                    i, len(train_dataloader), train_loss / train_step, 100.0 * train_all_correct / train_all_predict,
                    _attr_str
                ))

        train_acc = 100.0 * train_all_correct / train_all_predict
        val_loss, val_acc, val_f1 = evaluate(model, valid_dataloader, args, vocab)

        print(
            "[{:.2f}s] Pass!\nEnd of {} train_loss: {:.4f}, train_acc: {:.4f}, val_loss: {:.4f}, val_acc: {:.4f}, f1_score: {:.4f}".format(
                time.time() - begin_time, epoch, train_loss / train_step, train_acc, val_loss, val_acc, val_f1
            )
        )

        train_acc_history.append(train_acc)
        train_loss_history.append(train_loss / train_step)

        if epoch == 1 or float(val_acc) > max(val_acc_history) or float(val_f1) > max(val_f1_score_history):
            _tag = getattr(args, 'exp_tag', '')
            ckpt_name = 'best_model_%s_seed%d%s.pt' % (
                args.dataset or 'default', args.seed, '_' + _tag if _tag else '')
            torch.save({'model': model.state_dict(), 'args': vars(args)}, ckpt_name)
            print('Best model saved ->', ckpt_name)

            patience = 0
            test_loss, test_acc, test_f1, report, confusion = evaluate(model, test_dataloader, args, vocab,
                                                                       show_results=True, results_path='results/predictionsWO.json')

            in_test_epoch = epoch
            in_test_acc = test_acc
            in_test_f1 = test_f1

            print('-->In test: patience:{}, test_acc:{}, test_f1:{}'.format(patience, test_acc, test_f1))
        else:
            patience += 1

        val_acc_history.append(float(val_acc))
        val_f1_score_history.append(val_f1)

        if patience >= args.max_patience:
            print('Exceeding max patience', patience)

        print_memory_usage()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print('Training ended with {} epoches.'.format(epoch))
    _, last_test_acc, last_test_f1 = evaluate(model, test_dataloader, args, vocab)

    print('In Results: test_epoch:{}, test_acc:{}, test_f1:{}'.format(in_test_epoch, in_test_acc, in_test_f1))
    logger.info("Precision, Recall and F1-Score...")
    logger.info(report)
    logger.info("Confusion Matrix...")
    logger.info(confusion)
    print('Last In Results: test_epoch:{}, test_acc:{}, test_f1:{}'.format(epoch, last_test_acc, last_test_f1))


def run(args, vocab, tokenizer):
    print_arguments(args)

    train_dataloader, valid_dataloader, test_dataloader = load_data(args, vocab, tokenizer=tokenizer)

    args.mask_token_id = tokenizer.mask_token_id

    model = SL_GAT(args).to(device=args.device)

    if getattr(args, 'init_checkpoint', ''):
        _ck = torch.load(args.init_checkpoint, map_location='cpu')
        _sd = _ck.get('model', _ck)
        _model_dict = model.state_dict()
        _compat = {k: v for k, v in _sd.items()
                   if k in _model_dict and _model_dict[k].shape == v.shape}
        _miss = [k for k in _model_dict if k not in _compat]
        model.load_state_dict(_compat, strict=False)
        print('[init] from %s loaded %d/%d weights (%d layers missing or with a shape mismatch)'
              % (args.init_checkpoint, len(_compat), len(_model_dict), len(_miss)))
        if _miss:
            print('[init] examples not loaded: %s' % (_miss[:6],))

    if hasattr(model.intra_context_module, 'graph_gate'):
        init_bias = model.intra_context_module.graph_gate[0].bias
        nn.init.constant_(init_bias, -np.log(1.0 / args.graph_weight_init - 1.0) if args.graph_weight_init > 0 and args.graph_weight_init < 1 else 0.0)

    print(model)
    print('num parameters:', totally_parameters(model))

    bert_model = model.intra_context_module.context_encoder
    bert_params_dict = list(map(id, bert_model.parameters()))

    if not args.borrow_encoder and args.plus_AA:
        bert_model_2 = model.inter_context_module.con_aspect_graph_encoder
        bert_params_dict_2 = list(map(id, bert_model_2.parameters()))
        bert_params_dict += bert_params_dict_2

    base_params = filter(lambda p: id(p) not in bert_params_dict, model.parameters())
    optimizer_grouped_parameters = [
        {"params": [p for p in base_params if p.requires_grad]},
        {"params": [p for p in bert_model.parameters() if p.requires_grad], "lr": args.bert_lr}
    ]

    optimizer = torch.optim.Adam(optimizer_grouped_parameters, lr=args.lr, weight_decay=args.l2)

    scheduler = None
    if getattr(args, 'lr_scheduler', 0) > 0:
        total_steps = len(train_dataloader) * args.num_epoch
        warmup_steps = int(total_steps * getattr(args, 'lr_warmup_ratio', 0.1))
        if args.lr_scheduler == 1:
            from transformers import get_cosine_schedule_with_warmup
            scheduler = get_cosine_schedule_with_warmup(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        elif args.lr_scheduler == 2:
            from transformers import get_linear_schedule_with_warmup
            scheduler = get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        print('[scheduler] %s, total_steps=%d, warmup=%d'
              % ('cosine' if args.lr_scheduler == 1 else 'linear', total_steps, warmup_steps))

    train(args, vocab, tokenizer, train_dataloader, valid_dataloader, test_dataloader, model, optimizer, scheduler)


if __name__ == '__main__':
    args = get_parameter()
    bert_tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    setup_seed(args.seed)

    vocab = load_vocab(args)

    run(args, vocab, tokenizer=bert_tokenizer)
