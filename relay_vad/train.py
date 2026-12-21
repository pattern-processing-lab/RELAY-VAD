import json
import pickle
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import VideoDataset, ScoreCache, collate_evaluation
from .determinism import seed_everything, seed_worker
from .evaluate import predict, metrics
from .model import Model
from .objective import TrainingObjective


def make_loader(dataset, args, training):
    # Native-length test videos can be hundreds of MiB. Avoid retaining a
    # pinned allocator pool and multiple prefetched test batches between tests.
    workers = args.workers if training else args.eval_workers
    options = dict(
        batch_size=args.batch_size if training else 1,
        shuffle=training,
        num_workers=workers,
        pin_memory=training,
        drop_last=training,
        worker_init_fn=seed_worker,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
    )
    if workers:
        options.update(persistent_workers=training, prefetch_factor=2 if training else 1)
    if not training:
        options["collate_fn"] = collate_evaluation
    return DataLoader(dataset, **options)


def make_training_loaders(args):
    """Build paired training streams and native-length evaluation data."""
    normal, abnormal = [
        make_loader(
            VideoDataset(
                args.train_list,
                args.visual_prefix,
                args.text_prefix,
                args.clip_dim,
                args.dataset,
                label=label,
            ),
            args,
            True,
        )
        for label in (0, 1)
    ]
    test = make_loader(
        VideoDataset(
            args.test_list,
            args.visual_prefix,
            args.text_prefix,
            args.clip_dim,
            args.dataset,
            training=False,
        ),
        args,
        False,
    )
    return normal, abnormal, test


def make_optimizer(model, args):
    return torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
    )


def run(args, output, device="cuda"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    seed_everything(args.seed)
    normal, abnormal, test = make_training_loaders(args)
    model = Model(args).to(device)
    optimizer = make_optimizer(model, args)
    prism = ScoreCache(args.prism_first_cache, args.clip_dim)
    teacher = (
        ScoreCache(args.distill_teacher_cache, args.clip_dim)
        if hasattr(args, "distill_lambda_score")
        else None
    )
    objective = TrainingObjective(args, device, prism, teacher)
    with open(args.gt_dic_path, "rb") as handle:
        ground_truth = pickle.load(handle)
    best, best_step, best_metrics = -1.0, None, None
    total_steps = args.max_epoch
    # The historical "epoch" is ONE paired normal/abnormal optimizer step.
    # Iterators are reset independently when each loader is exhausted.
    for step in range(1, total_steps + 1):
        if (step - 1) % len(normal) == 0:
            normal_iter = iter(normal)
        if (step - 1) % len(abnormal) == 0:
            abnormal_iter = iter(abnormal)
        normal_batch, abnormal_batch = next(normal_iter), next(abnormal_iter)
        loss, terms = objective(model, normal_batch, abnormal_batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        record = dict(
            step=step, loss=float(loss.detach()), **{k: float(v.detach()) for k, v in terms.items()}
        )
        should_evaluate = step > 50 and (step % args.test_interval == 0 or step == total_steps)
        if should_evaluate:
            values = metrics(predict(model, test, device), ground_truth)
            record["evaluation"] = values
            score = values["auc" if args.dataset == "ucf" else "ap"]
            if score > best:
                best, best_step, best_metrics = score, step, values
                torch.save(model.state_dict(), output / "best.pkl")
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 5 == 0 or step == 1:
            print(json.dumps(record), flush=True)
    result = dict(
        best_step=best_step,
        best=best_metrics,
        completed_steps=step,
        exit_code=0,
    )
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
