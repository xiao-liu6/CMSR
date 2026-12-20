"""Train and evaluate CMSR from verified official images and final checkpoints."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import train
import torch
from torch.nn import functional as F
from PIL import Image
from dassl.data.transforms import build_transform
from dassl.utils import set_random_seed
from tools.split_protocol import official_split_spec, validate_official_split
from trainers import icsr
from trainers.srm import fit_srm, predict_srm

ROOT = Path(__file__).resolve().parent
NAMES = {n.lower(): n for n in ('BUSI', 'CHMNIST', 'Kvasir', 'LungColon')}
TRAINERS = {'baseline': 'BiomedCoOp_BiomedCLIP', 'static': 'BiomedCoOp_SVFM_BiomedCLIP'}


def source(args, dataset, shot, seed, module):
    return args.output_root / "upstream" / module / dataset / f"shots_{shot}" / f"seed{seed}"


def train_command(args, dataset, shot, seed, module):
    folder = NAMES[dataset]
    split = official_split_spec(folder)['filename']
    output = source(args, dataset, shot, seed, module)
    command = [sys.executable, str(ROOT / "train.py"), "--root", str(args.root),
               "--seed", str(seed), "--trainer", TRAINERS[module], "--skip-env-info",
               "--dataset-config-file", f"configs/datasets/{dataset}.yaml",
               "--config-file", f"configs/trainers/BiomedCoOp/few_shot/{dataset}.yaml",
               "--output-dir", str(output)]
    options = {
        "DATASET.NUM_SHOTS": shot, "DATASET.SPLIT_FILE": str(args.root / folder / split),
        "DATASET.FULL_VALIDATION_FOR_FUSION": False, "DATASET.FULL_VALIDATION_FOR_SELECTION": False,
        "DATALOADER.NUM_WORKERS": 0, "DATALOADER.TRAIN_X.BATCH_SIZE": args.train_batch_size,
        "DATALOADER.TEST.BATCH_SIZE": args.test_batch_size,
        "TRAINER.BIOMEDCOOP.N_CTX": 4, "TRAINER.BIOMEDCOOP.CSC": False,
        "TRAINER.BIOMEDCOOP.CLASS_TOKEN_POSITION": "end", "TRAINER.BIOMEDCOOP.PREC": "fp32",
        "TRAINER.SCAS.ENABLED": False, "TRAINER.MSCEA.ENABLED": False,
        "TRAINER.M2_SVFM.ENABLED": False, "TRAINER.FULL_JOINT.ENABLED": False,
        "OPTIM.MAX_EPOCH": 100, "TRAIN.CHECKPOINT_FREQ": 10, "TEST.FINAL_MODEL": "last_step",
        "TEST.SPLIT": "val", "TEST.SAVE_PREDICTIONS": True,
    }
    if module == "static":
        options.update({"TRAINER.SVFM.VARIANT": "c3", "TRAINER.SVFM.PROMPT_MODE": "joint",
                        "TRAINER.SVFM.SELECTION_ENABLED": False, "TRAINER.SVFM.FREQUENCY_CONDITIONING": False,
                        "TRAINER.SVFM.IMAGE_LAYER_INDICES": "[0,1,2,3,4,5,6,7,8,9,10,11]",
                        "TRAINER.SVFM.TEXT_LAYER_INDICES": "[0,1,2,3,4,5,6,7,8,9,10,11]",
                        "TRAINER.SVFM.ADAPT_QKV": True, "TRAINER.SVFM.ADAPT_ATTENTION_OUTPUT": True,
                        "TRAINER.SVFM.ADAPT_MLP_INPUT": True, "TRAINER.SVFM.ADAPT_MLP_OUTPUT": True,
                        "TRAINER.SVFM.SPECTRAL_L2_WEIGHT": 0.0,
                        "TRAINER.SVFM.LR": 0.002, "TRAINER.SVFM.WEIGHT_DECAY": 0.01})
    command += [str(value) for pair in options.items() for value in pair]
    return command




def dataset_rows(dataset):
    return [[dict(path=x.impath, label=int(x.label)) for x in part]
            for part in (dataset.train_x, dataset.val, dataset.test)]


def labels(rows):
    return torch.tensor([x['label'] for x in rows])


@torch.no_grad()
def text_features(model):
    text = model.text_encoder(model.prompt_learner(), model.tokenized_prompts)
    return F.normalize(text.float(), dim=-1, eps=1e-6), model.logit_scale.exp().float()


@torch.no_grad()
def static_predictions(model, cfg, rows, device):
    transform = build_transform(cfg, is_train=False)
    text, scale = text_features(model)
    size = cfg.DATALOADER.TEST.BATCH_SIZE
    result = []
    for part in rows:
        features, logits = [], []
        for i in range(0, len(part), size):
            batch = []
            for item in part[i:i+size]:
                with Image.open(item['path']) as im:
                    batch.append(transform(im.convert('RGB')))
            images = torch.stack(batch).to(device, dtype=model.dtype)
            z = F.normalize(model.image_encoder(images).float(), dim=-1, eps=1e-6)
            features.append(z.cpu())
            logits.append((scale * z @ text.T).cpu())
        z, scores = torch.cat(features), torch.cat(logits)
        if not result:
            state = fit_srm(z, labels(part), scores)
            result.append(None)
        else:
            result.append((scores.softmax(-1), predict_srm(state, z), labels(part)))
    return result[1:]


def semantic_predictions(model, rows, seed, device):
    args = icsr.defaults()
    text, scale = text_features(model)
    train_t, eval_t = icsr.transforms()
    sz, st = icsr.extract(model.image_encoder, rows[0], train_t, args.views, device, 1000+seed)
    vz, vt = icsr.extract(model.image_encoder, rows[1], eval_t, 1, device, 0)
    heads = []
    for h in range(icsr.HEADS):
        torch.manual_seed(seed * 100 + h)
        head = icsr.ICSR(rank=args.rank, token_drop=args.token_drop)
        icsr.train_head(head, text, float(scale), sz, st, labels(rows[0]), vz, vt,
                        labels(rows[1]), args, device)
        heads.append(head.eval())
    probs = []
    with torch.no_grad():
        for i in range(0, len(rows[2]), 128):
            z, tokens = icsr.extract(model.image_encoder, rows[2][i:i+128], eval_t, 1, device, 0)
            z, tokens = z.to(device), [t.to(device) for t in tokens]
            probs.append(torch.stack([h(z, text, tokens, float(scale)).softmax(-1).cpu()
                                      for h in heads]).mean(0))
    return torch.cat(probs)


def select_weight(validation):
    from statistics import mean
    def rank(w):
        scores = [icsr.metrics(w*a + (1-w)*b, y) for a, b, y in validation]
        return (round(mean(s['acc'] for s in scores), 10),
                round(mean(s['macro_f1'] for s in scores), 10), -abs(w-.5), w)
    return max((0., .1, .25, .5, .75, .9, 1.), key=rank)


def evaluate(args, configs):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    results, membership = {}, {}
    for arm in ('static', 'baseline'):
        for seed in args.seeds:
            cfg = configs[arm, seed]
            directory = Path(cfg.OUTPUT_DIR)
            manifest = json.loads((directory / 'experiment_manifest.json').read_text())
            if (manifest['dataset'], manifest['seed'], manifest['num_shots'], manifest['trainer'],
                manifest['official_split']['canonical_json_sha256']) != (cfg.DATASET.NAME, seed,
                    args.shots, TRAINERS[arm], official_split_spec(cfg.DATASET.NAME)['canonical_json_sha256']):
                raise ValueError(f'Checkpoint provenance mismatch: {directory}')
            set_random_seed(seed)
            trainer = train.build_trainer(cfg)
            trainer.load_model(str(directory), epoch=100)
            model = getattr(trainer.model, 'module', trainer.model).eval().requires_grad_(False)
            rows = dataset_rows(trainer.dm.dataset)
            if arm == 'static':
                membership[seed] = rows
                results[seed] = static_predictions(model, cfg, rows, trainer.device)
            else:
                if rows != membership[seed]:
                    raise ValueError('Image order or labels differ between branches')
                bag = semantic_predictions(model, rows, seed, trainer.device)
                a, b, y = results[seed][1]
                srm = weight*a + (1-weight)*b
                final = icsr.geo(srm, bag, args.fusion_weight)
                scores[seed] = {name: icsr.metrics(p, y) for name, p in
                                [('static', a), ('srm_svf', srm), ('icsr', bag), ('cmsr', final)]}
            del trainer, model
            gc.collect()
        if arm == 'static':
            weight = args.static_weight
            if weight is None:
                weight = select_weight([v[0] for v in results.values()])
            scores = {}
    report = dict(dataset=args.dataset, shots=args.shots, static_weight=weight,
                  fusion_weight=args.fusion_weight, scores=scores)
    path = args.output_root / args.dataset / f'shots_{args.shots}' / 'metrics.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(report, f, indent=2)
    print(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['check', 'train', 'evaluate'])
    p.add_argument('--dataset', required=True, choices=NAMES)
    p.add_argument('--shots', type=int, choices=[1,2,4,8,16], default=8)
    p.add_argument('--seeds', type=int, choices=[1,2,3], nargs='+', default=[1,2,3])
    p.add_argument('--root', type=Path, default=ROOT/'data')
    p.add_argument('--output-root', type=Path, default=ROOT/'output/cmsr_minimal')
    p.add_argument('--static-weight', type=float, help='Fixed Static-SVF share; otherwise select on validation')
    p.add_argument('--fusion-weight', type=float, help='Preselected ICSR share, required for evaluation')
    args = p.parse_args()
    args.train_batch_size, args.test_batch_size = 4, 16
    args.root, args.output_root = args.root.resolve(), args.output_root.resolve()
    if len(set(args.seeds)) != len(args.seeds):
        p.error('Duplicate seeds')
    if any(x is not None and not 0 <= x <= 1 for x in (args.static_weight, args.fusion_weight)):
        p.error('Weights must be in [0, 1]')
    if args.stage == 'evaluate':
        if args.fusion_weight is None:
            p.error('Provide a validation-selected --fusion-weight')
        if args.static_weight is None and set(args.seeds) != {1,2,3}:
            p.error('Use all three seeds for weight selection or specify --static-weight')
        if (args.output_root / args.dataset / f'shots_{args.shots}' / 'metrics.json').exists():
            p.error('Refusing to overwrite an existing report')
    name = NAMES[args.dataset]
    validate_official_split(args.root/name/official_split_spec(name)['filename'], name)
    configs = {}
    for arm in TRAINERS:
        for seed in args.seeds:
            cmd = train_command(args, args.dataset, args.shots, seed, arm)
            cfg = train.setup_cfg(train.parse_args(cmd[2:]))
            configs[arm,seed] = cfg
            if args.stage == 'train':
                subprocess.run(cmd, cwd=ROOT, check=True)
            print(arm, seed, cfg.DATASET.NAME, cfg.DATASET.NUM_SHOTS)
    if args.stage == 'evaluate':
        evaluate(args, configs)


if __name__ == '__main__':
    main()
