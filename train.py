import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

warnings.filterwarnings(
    "ignore",
    message="`torch.utils._pytree._register_pytree_node` is deprecated.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message="Importing from timm.models.layers is deprecated.*",
    category=FutureWarning,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "Dassl.pytorch"))
import torch

from dassl.utils import setup_logger, set_random_seed, collect_env_info
from dassl.config import get_cfg_default
from dassl.engine import build_trainer


import tools.data  # Register the official datasets.

import trainers.BiomedCoOp.biomedcoop_biomedclip
import trainers.FCSVM.biomedcoop_svfm
from tools.experiment_manifest import write_experiment_manifest
from tools.validation_protocol import validate_validation_protocol

def print_args(args, cfg):
    print("***************")
    print("** Arguments **")
    print("***************")
    optkeys = list(args.__dict__.keys())
    optkeys.sort()
    for key in optkeys:
        print("{}: {}".format(key, args.__dict__[key]))
    print("************")
    print("** Config **")
    print("************")
    print(cfg)


def reset_cfg(cfg, args):
    if args.root:
        cfg.DATASET.ROOT = args.root

    if args.output_dir:
        cfg.OUTPUT_DIR = args.output_dir

    if args.resume:
        cfg.RESUME = args.resume

    if args.seed:
        cfg.SEED = args.seed

    if args.source_domains:
        cfg.DATASET.SOURCE_DOMAINS = args.source_domains

    if args.target_domains:
        cfg.DATASET.TARGET_DOMAINS = args.target_domains

    if args.transforms:
        cfg.INPUT.TRANSFORMS = args.transforms

    if args.trainer:
        cfg.TRAINER.NAME = args.trainer

    if args.backbone:
        cfg.MODEL.BACKBONE.NAME = args.backbone

    if args.head:
        cfg.MODEL.HEAD.NAME = args.head


def _slice_benchmark_input(value, size):
    if torch.is_tensor(value):
        return value[:size]
    if isinstance(value, dict):
        return {key: _slice_benchmark_input(item, size) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_benchmark_input(item, size) for item in value)
    if isinstance(value, list):
        return [_slice_benchmark_input(item, size) for item in value]
    return value


def _benchmark_batch_size(value):
    if torch.is_tensor(value) and value.ndim > 0:
        return int(value.shape[0])
    if isinstance(value, dict):
        for item in value.values():
            result = _benchmark_batch_size(item)
            if result is not None:
                return result
    if isinstance(value, (tuple, list)):
        for item in value:
            result = _benchmark_batch_size(item)
            if result is not None:
                return result
    return None


def _unique_parameter_counts(trainer):
    modules = []
    model = getattr(trainer, "model", None)
    if isinstance(model, torch.nn.Module):
        modules.append(model)
    for module in getattr(trainer, "_models", {}).values():
        if isinstance(module, torch.nn.Module):
            modules.append(module)
    seen, total, trainable = set(), 0, 0
    for module in modules:
        for parameter in module.parameters():
            identity = id(parameter)
            if identity in seen:
                continue
            seen.add(identity)
            count = int(parameter.numel())
            total += count
            if parameter.requires_grad:
                trainable += count
    return total, trainable


@torch.no_grad()
def benchmark_efficiency(trainer, cfg, args):
    if args.benchmark_warmup < 0 or args.benchmark_repeats < 1:
        raise ValueError("benchmark warm-up must be non-negative and repeats must be positive")
    if args.benchmark_batch_size < 1:
        raise ValueError("benchmark batch size must be positive")

    trainer.set_model_mode("eval")
    data_loader = trainer.val_loader if cfg.TEST.SPLIT == "val" else trainer.test_loader
    if data_loader is None:
        raise RuntimeError("the requested benchmark split has no data loader")
    batch = next(iter(data_loader))
    benchmark_input, _ = trainer.parse_batch_test(batch)
    available = _benchmark_batch_size(benchmark_input)
    if available is None:
        raise TypeError("unable to infer the batch dimension of benchmark input")
    batch_size = min(int(args.benchmark_batch_size), available)
    benchmark_input = _slice_benchmark_input(benchmark_input, batch_size)
    inference = getattr(trainer, "efficiency_inference", trainer.model_inference)
    inference_entrypoint = getattr(inference, "__name__", type(inference).__name__)

    for _ in range(args.benchmark_warmup):
        inference(benchmark_input)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    total_parameters, trainable_parameters = _unique_parameter_counts(trainer)
    allocated_before_mb = None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        allocated_before_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    latencies_ms = []
    if torch.cuda.is_available():
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.benchmark_repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.benchmark_repeats)]
        for start, end in zip(starts, ends):
            start.record()
            inference(benchmark_input)
            end.record()
        torch.cuda.synchronize()
        latencies_ms = [
            float(start.elapsed_time(end)) / batch_size for start, end in zip(starts, ends)
        ]
    else:
        for _ in range(args.benchmark_repeats):
            start = time.perf_counter()
            inference(benchmark_input)
            latencies_ms.append(1000.0 * (time.perf_counter() - start) / batch_size)

    peak_memory_mb = None
    if torch.cuda.is_available():
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    profiled_flops = None
    profiler_error = None
    if not args.benchmark_skip_flops:
        try:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(
                activities=activities,
                record_shapes=True,
                with_flops=True,
            ) as profiler:
                inference(benchmark_input)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            value = sum(float(event.flops or 0.0) for event in profiler.key_averages())
            profiled_flops = value / batch_size if value > 0 else None
        except Exception as error:
            profiler_error = f"{type(error).__name__}: {error}"

    ordered = sorted(latencies_ms)
    percentile_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    mean_latency = statistics.fmean(latencies_ms)
    result = {
        "protocol": "model_inference_efficiency_v1",
        "trainer": cfg.TRAINER.NAME,
        "dataset": cfg.DATASET.NAME,
        "shots": int(cfg.DATASET.NUM_SHOTS),
        "seed": int(cfg.SEED),
        "precision": str(cfg.TRAINER.BIOMEDCOOP.PREC),
        "test_batch_size_config": int(cfg.DATALOADER.TEST.BATCH_SIZE),
        "benchmark_batch_size": batch_size,
        "warmup_iterations": int(args.benchmark_warmup),
        "timed_iterations": int(args.benchmark_repeats),
        "data_loading_included": False,
        "checkpoint_loading_included": False,
        "model_inference_included": True,
        "inference_entrypoint": inference_entrypoint,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "profiled_flops_per_image": profiled_flops,
        "flops_scope": "PyTorch profiler supported operations in selected inference entrypoint",
        "profiler_error": profiler_error,
        "allocated_memory_before_timing_mb": allocated_before_mb,
        "peak_allocated_memory_mb": peak_memory_mb,
        "latency_ms_per_image_mean": mean_latency,
        "latency_ms_per_image_median": statistics.median(latencies_ms),
        "latency_ms_per_image_sd": statistics.stdev(latencies_ms)
        if len(latencies_ms) > 1
        else 0.0,
        "latency_ms_per_image_p95": ordered[percentile_index],
        "throughput_images_per_second": 1000.0 / mean_latency,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "pytorch": torch.__version__,
    }
    output = (
        Path(args.benchmark_output).resolve()
        if args.benchmark_output
        else Path(cfg.OUTPUT_DIR).resolve() / "efficiency_benchmark.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Efficiency benchmark saved to {output}")
    return result



def extend_cfg(cfg):
    """
    Add new config variables.

    E.g.
        from yacs.config import CfgNode as CN
        cfg.TRAINER.MY_MODEL = CN()
        cfg.TRAINER.MY_MODEL.PARAM_A = 1.
        cfg.TRAINER.MY_MODEL.PARAM_B = 0.5
        cfg.TRAINER.MY_MODEL.PARAM_C = False
    """
    from yacs.config import CfgNode as CN

    cfg.DATASET.SUBSAMPLE_CLASSES = "all"  # all, base or new
    # Empty selects the published BiomedCoOp JSON. Explicit paths are accepted
    # only when they exactly match the approved official partition.
    cfg.DATASET.SPLIT_FILE = ""
    # The cleaned baseline/V11/MS-CEA-v15 protocol does not use validation
    # data for module selection or fusion.
    cfg.DATASET.FULL_VALIDATION_FOR_FUSION = False
    cfg.DATASET.FULL_VALIDATION_FOR_SELECTION = False
    cfg.TEST.SELECTION_METRIC = "accuracy"
    cfg.TEST.SAVE_PREDICTIONS = False
    # Paper blind evaluation exports predictions only. Ground-truth labels
    # are neither evaluated nor serialized by the development process; an
    # independent data steward scores the frozen submission afterwards.
    cfg.TEST.BLIND_EXPORT_ONLY = False
    # Make checkpoint tie handling explicit. The clean protocol keeps the
    # earliest checkpoint when validation scores tie.
    cfg.TEST.BEST_VAL_TIE_BREAK = "earliest"
    cfg.TEST.VAL_FREQ = 1

    cfg.TRAINER.BIOMEDCOOP = CN()
    cfg.TRAINER.BIOMEDCOOP.CTX_INIT = "a photo of a"  # initialization words
    cfg.TRAINER.BIOMEDCOOP.CSC = False  # class-specific context
    cfg.TRAINER.BIOMEDCOOP.CLASS_TOKEN_POSITION = "end"  # 'middle' or 'end' or 'front'
    cfg.TRAINER.BIOMEDCOOP.N_CTX = 4  # number of context vectors
    cfg.TRAINER.BIOMEDCOOP.PREC = "fp32"  # fp16, fp32, amp
    cfg.TRAINER.BIOMEDCOOP.SCCM_LAMBDA = 1.0
    cfg.TRAINER.BIOMEDCOOP.KDSP_LAMBDA = 1.0
    cfg.TRAINER.BIOMEDCOOP.TAU = 1.5

    cfg.TRAINER.SVFM = CN()
    cfg.TRAINER.SVFM.VARIANT = "c3"
    cfg.TRAINER.SVFM.IMAGE_LAYER_INDICES = list(range(12))
    cfg.TRAINER.SVFM.TEXT_LAYER_INDICES = list(range(12))
    cfg.TRAINER.SVFM.ADAPT_QKV = True
    cfg.TRAINER.SVFM.ADAPT_ATTENTION_OUTPUT = True
    cfg.TRAINER.SVFM.ADAPT_MLP_INPUT = True
    cfg.TRAINER.SVFM.ADAPT_MLP_OUTPUT = True
    cfg.TRAINER.SVFM.FREQUENCY_CONDITIONING = True
    cfg.TRAINER.SVFM.FREQUENCY_HIDDEN_DIM = 16
    cfg.TRAINER.SVFM.FREQUENCY_GROUPS = 8
    cfg.TRAINER.SVFM.CONDITIONAL_LAYER_INDICES = [8, 9, 10, 11]
    cfg.TRAINER.SVFM.DESCRIPTOR_LAYER_INDICES = [3, 7, 11]
    cfg.TRAINER.SVFM.CONDITIONAL_QKV_COMPONENTS = [2]
    cfg.TRAINER.SVFM.CONDITIONAL_ATTENTION_OUTPUT = True
    cfg.TRAINER.SVFM.CONDITIONAL_MLP_INPUT = False
    cfg.TRAINER.SVFM.CONDITIONAL_MLP_OUTPUT = True
    cfg.TRAINER.SVFM.CONDITIONAL_INIT_SCALE = 1e-2
    cfg.TRAINER.SVFM.CONDITIONAL_MAX_RELATIVE_SCALE = 5e-2
    cfg.TRAINER.SVFM.SPECTRAL_BASIS_COUNT = 4
    cfg.TRAINER.SVFM.BASIS_ORTHOGONALITY_WEIGHT = 1e-2
    # C10 safe, label-free inference gate and optional dataset-level focus.
    # Empty focus indices keep the objective dataset agnostic.
    cfg.TRAINER.SVFM.SAFE_GATE_FLOOR = 0.10
    cfg.TRAINER.SVFM.SAFE_GATE_UNCERTAINTY_WEIGHT = 0.50
    cfg.TRAINER.SVFM.FOCUS_CLASS_INDICES = []
    cfg.TRAINER.SVFM.FOCUS_RESCUE_WEIGHT = 2.0
    cfg.TRAINER.SVFM.NONFOCUS_PROTECTION_WEIGHT = 2.0
    cfg.TRAINER.SVFM.LOW_FREQUENCY_BOUNDARY = 0.15
    cfg.TRAINER.SVFM.HIGH_FREQUENCY_BOUNDARY = 0.35
    cfg.TRAINER.SVFM.MAX_CONDITIONAL_RISK = 0.25
    cfg.TRAINER.SVFM.MIN_CONDITIONAL_RISK = 0.05
    cfg.TRAINER.SVFM.CONFIDENCE_THRESHOLD = 0.70
    cfg.TRAINER.SVFM.PRESERVATION_TEMPERATURE = 1.0
    cfg.TRAINER.SVFM.PRESERVATION_WEIGHT = 0.10
    cfg.TRAINER.SVFM.CONSISTENCY_WEIGHT = 0.01
    cfg.TRAINER.SVFM.CONSISTENCY_NOISE_STD = 0.01
    cfg.TRAINER.SVFM.TOKEN_TOPK_FRACTION = 0.125
    cfg.TRAINER.SVFM.HARD_RESIDUAL_WEIGHT = 0.25
    cfg.TRAINER.SVFM.MARGIN_WEIGHT = 0.10
    cfg.TRAINER.SVFM.MARGIN_TARGET = 0.25
    cfg.TRAINER.SVFM.RISK_SUPERVISION_WEIGHT = 0.05
    cfg.TRAINER.SVFM.SPECTRAL_L2_WEIGHT = 0.0
    cfg.TRAINER.SVFM.CONDITIONAL_L2_WEIGHT = 1e-4
    # Support-Calibrated Static-SVF experimental variant. When enabled, the
    # train support set selects one fixed, query-invariant spectral subspace.
    # Defaults preserve the original full-spectrum Static-SVF exactly.
    cfg.TRAINER.SVFM.SELECTION_ENABLED = False
    cfg.TRAINER.SVFM.SELECTION_SCORE = "support_rms"
    cfg.TRAINER.SVFM.BUDGET_RATIO = 1.0
    cfg.TRAINER.SVFM.BUDGET_SCOPE = "global"
    cfg.TRAINER.SVFM.CALIBRATION_VIEWS = 4
    cfg.TRAINER.SVFM.SELECTION_SEED = 1
    cfg.TRAINER.SVFM.SELECTION_MANIFEST = ""
    # View-Consistent Hierarchical SVF. Opt-in replacement for free C3 spectra.
    cfg.TRAINER.SVFM.VC_HSVF = CN()
    cfg.TRAINER.SVFM.VC_HSVF.ENABLED = False
    cfg.TRAINER.SVFM.VC_HSVF.BAND_ENABLED = True
    cfg.TRAINER.SVFM.VC_HSVF.BANDS = 4
    cfg.TRAINER.SVFM.VC_HSVF.RATIO = 0.20
    cfg.TRAINER.SVFM.VC_HSVF.VIEWS = 3
    cfg.TRAINER.SVFM.VC_HSVF.SEED = 1
    cfg.TRAINER.SVFM.VC_HSVF.MANIFEST = ""
    # Rank-aware cross-modal spectral modulation (opt-in; legacy Static-SVF unchanged).
    cfg.TRAINER.SVFM.RASM = CN()
    cfg.TRAINER.SVFM.RASM.ENABLED = False
    cfg.TRAINER.SVFM.RASM.BASES = 6
    cfg.TRAINER.SVFM.RASM.SHARING = "shared_modality"  # shared_modality / shared / modality
    cfg.TRAINER.SVFM.RASM.RESIDUAL = "none"  # none / full
    # Cross-support spectral transfer (opt-in; legacy Static-SVF unchanged).
    cfg.TRAINER.SVFM.CSST = CN()
    cfg.TRAINER.SVFM.CSST.ENABLED = False
    cfg.TRAINER.SVFM.CSST.METHOD = "transfer"  # transfer / gradient / random
    cfg.TRAINER.SVFM.CSST.RANK = 8
    cfg.TRAINER.SVFM.CSST.SPLITS = 4
    cfg.TRAINER.SVFM.CSST.VIEWS = 1
    cfg.TRAINER.SVFM.CSST.SEED = 1
    cfg.TRAINER.SVFM.CSST.MANIFEST = ""
    cfg.TRAINER.SVFM.SDP = CN()
    cfg.TRAINER.SVFM.SDP.ENABLED = False
    cfg.TRAINER.SVFM.SDP.CALIBRATION = ""
    cfg.TRAINER.SVFM.SDP.USE_FIXED_PRECISION = False
    cfg.TRAINER.SVFM.SDP.PROXIMAL = True
    # "joint" is the fair Baseline+M3 protocol: the BiomedCoOp prompt and
    # M3 are learned together for the same 100 epochs. "frozen_baseline" is
    # retained only for two-stage diagnostic experiments.
    cfg.TRAINER.SVFM.PROMPT_MODE = "joint"
    cfg.TRAINER.SVFM.BASELINE_PROMPT_CHECKPOINT = ""
    cfg.TRAINER.SVFM.LR = 2e-3
    cfg.TRAINER.SVFM.WEIGHT_DECAY = 1e-2
    cfg.TRAINER.SVFM.ADAM_BETA1 = 0.9
    cfg.TRAINER.SVFM.ADAM_BETA2 = 0.999

    cfg.TRAINER.SCAS = CN()
    cfg.TRAINER.SCAS.ENABLED = False
    cfg.TRAINER.SCAS.VERSION = "v3"
    cfg.TRAINER.SCAS.WARMUP_EPOCHS = 1
    cfg.TRAINER.SCAS.TEMPERATURE = 0.07
    cfg.TRAINER.SCAS.TOPK = 10
    cfg.TRAINER.SCAS.PRIOR_COUNT = 2.0
    cfg.TRAINER.SCAS.NEGATIVE_WEIGHT = 1.0
    cfg.TRAINER.SCAS.SEMANTIC_WEIGHT = 0.05
    cfg.TRAINER.SCAS.KD_BLEND = 0.0
    cfg.TRAINER.SCAS.UTILITY_TEMPERATURE = 0.05
    cfg.TRAINER.SCAS.UTILITY_LCB_Z = 1.0
    cfg.TRAINER.SCAS.MIN_UTILITY = 0.0
    cfg.TRAINER.SCAS.MAX_GATE = 0.25
    cfg.TRAINER.SCAS.MIN_SUPPORT_COUNT = 2
    cfg.TRAINER.SCAS.UTILITY_BALANCED_ACCURACY_WEIGHT = 0.50
    cfg.TRAINER.SCAS.UTILITY_HARM_WEIGHT = 2.0
    cfg.TRAINER.SCAS.RESIDUAL_RANK = 4
    cfg.TRAINER.SCAS.RESIDUAL_SCALE = 0.10
    cfg.TRAINER.SCAS.RESIDUAL_CE_WEIGHT = 0.0
    cfg.TRAINER.SCAS.RESIDUAL_L2_WEIGHT = 0.01
    cfg.TRAINER.SCAS.TEACHER_ANCHOR_BLEND = 0.75
    cfg.TRAINER.SCAS.VALIDATION_VETO = True

    cfg.TRAINER.BIOMEDCOOP.N_PROMPTS = 50
    cfg.TRAINER.SVFM.ETA_MIN = 1e-6
    cfg.TRAINER.SCAS.MIN_VALIDATION_UTILITY = 0.0
    for name in ('FULL_JOINT', 'M2_SVFM', 'MSCEA'):
        setattr(cfg.TRAINER, name, CN({'ENABLED': False}))


def setup_cfg(args):
    cfg = get_cfg_default()
    extend_cfg(cfg)

    # 1. From the dataset config file
    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)

    # 2. From the method config file
    if args.config_file:
        cfg.merge_from_file(args.config_file)

    # 3. From input arguments
    reset_cfg(cfg, args)

    # 4. From optional input arguments
    cfg.merge_from_list(args.opts)

    validate_validation_protocol(cfg)

    cfg.freeze()

    return cfg


def main(args):
    cfg = setup_cfg(args)
    if cfg.SEED >= 0:
        print("Setting fixed seed: {}".format(cfg.SEED))
        set_random_seed(cfg.SEED)
    setup_logger(cfg.OUTPUT_DIR)

    if cfg.SEED >= 0:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        print(
            "Deterministic protocol enabled: cudnn.benchmark=False, "
            "cudnn.deterministic=True"
        )

    print_args(args, cfg)
    manifest_path = write_experiment_manifest(cfg, args)
    print(f"Experiment manifest: {manifest_path}")
    if args.skip_env_info:
        print("System info collection skipped by command-line option.\n")
    else:
        print("Collecting env info ...")
        try:
            env_info = collect_env_info()
            print("** System info **\n{}\n".format(env_info))
        except Exception as err:
            print(f"System info collection skipped: {err}\n")

    trainer = build_trainer(cfg)
    print("Trainer built successfully.")

    if getattr(args, "smoke_step", False):
        if cfg.TRAINER.NAME not in {"M2_SVFM_BiomedCLIP", "BiomedCoOp_ViewSVF_BiomedCLIP", "BiomedCoOp_MarginMRVA_BiomedCLIP", "BiomedCoOp_SVFMViewGuard_BiomedCLIP", "BiomedCoOp_MRVAAlignedSVF_BiomedCLIP", "BiomedCoOp_SVFM_BiomedCLIP"} or args.eval_only:
            raise ValueError('--smoke-step is only for supported training diagnostics')
        import json
        trainer.set_model_mode("train")
        trainer.epoch = 0
        trainer.batch_idx = 0
        trainer.num_batches = len(trainer.train_loader_x) + 1
        batch = next(iter(trainer.train_loader_x))
        summary = trainer.forward_backward(batch)
        trainer.set_model_mode("eval")
        with torch.no_grad():
            logits = trainer.model_inference(batch["img"].to(trainer.device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite smoke inference logits')
        if cfg.TRAINER.NAME == "BiomedCoOp_ViewSVF_BiomedCLIP":
            import io
            # Check serialization/restoration on the real model without leaving
            # a diagnostic checkpoint that could be mistaken for a trained run.
            payload = io.BytesIO()
            torch.save({name: model.state_dict() for name, model in trainer._models.items()}, payload)
            payload.seek(0)
            states = torch.load(payload, map_location=trainer.device, weights_only=False)
            for name, model in trainer._models.items():
                model.load_state_dict(states[name], strict=True)
            with torch.no_grad():
                restored = trainer.model_inference(batch["img"].to(trainer.device))
            torch.testing.assert_close(restored, logits, rtol=0, atol=0)
            summary["checkpoint_roundtrip_exact"] = True
            controller = trainer.view_controller
            if controller.has_spectrum and summary["local_spectral_relative_norm_after_update"] <= 0:
                raise RuntimeError('Local spectrum did not update in the smoke step')
        summary["diagnostic_only"] = True
        summary["training_steps"] = 1
        summary["test_evaluated"] = False
        with open(Path(cfg.OUTPUT_DIR) / "smoke_step.json", "w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
        print("Single-step smoke check complete; no checkpoint or final accuracy produced.")
        return

    if args.eval_only:
        trainer.load_model(args.model_dir, epoch=args.load_epoch)
        if args.benchmark_efficiency:
            benchmark_efficiency(trainer, cfg, args)
            return
        trainer.test()
        return

    if not args.no_train:
        trainer.train()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="", help="path to dataset")
    parser.add_argument("--output-dir", type=str, default="", help="output directory")
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="checkpoint directory (from which the training resumes)",
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="random seed for this single training process"
    )
    parser.add_argument(
        "--source-domains", type=str, nargs="+", help="source domains for DA/DG"
    )
    parser.add_argument(
        "--target-domains", type=str, nargs="+", help="target domains for DA/DG"
    )
    parser.add_argument(
        "--transforms", type=str, nargs="+", help="data augmentation methods"
    )
    parser.add_argument(
        "--config-file", type=str, default="", help="path to config file"
    )
    parser.add_argument(
        "--dataset-config-file",
        type=str,
        default="",
        help="path to config file for dataset setup",
    )
    parser.add_argument("--trainer", type=str, default="", help="name of trainer")
    parser.add_argument("--backbone", type=str, default="", help="name of CNN backbone")
    parser.add_argument("--head", type=str, default="", help="name of head")
    parser.add_argument(
        "--skip-env-info",
        action="store_true",
        help="skip optional system diagnostics that can stall on Windows",
    )
    parser.add_argument("--eval-only", action="store_true", help="evaluation only")
    parser.add_argument(
        "--benchmark-efficiency",
        action="store_true",
        help="benchmark model_inference after loading an evaluation checkpoint",
    )
    parser.add_argument(
        "--benchmark-warmup",
        type=int,
        default=50,
        help="number of unmeasured model_inference warm-up iterations",
    )
    parser.add_argument(
        "--benchmark-repeats",
        type=int,
        default=200,
        help="number of timed model_inference iterations",
    )
    parser.add_argument(
        "--benchmark-batch-size",
        type=int,
        default=1,
        help="number of images from the first evaluation batch used for benchmarking",
    )
    parser.add_argument(
        "--benchmark-output",
        type=str,
        default="",
        help="JSON output path for the efficiency benchmark",
    )
    parser.add_argument(
        "--benchmark-skip-flops",
        action="store_true",
        help="skip the one-iteration PyTorch profiler FLOP estimate",
    )
    parser.add_argument("--smoke-step", action="store_true",
                        help="M2-SVF/View-SVF: one training update and inference sanity check")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="",
        help="load model from this directory for eval-only mode",
    )
    parser.add_argument(
        "--load-epoch", type=int, help="load model weights at this epoch for evaluation"
    )
    parser.add_argument(
        "--no-train", action="store_true", help="do not call trainer.train()"
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="modify config options using the command-line",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
