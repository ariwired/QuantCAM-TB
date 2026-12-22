"""Estágio 07: braço B (ONNX Runtime, CPU). Exporta o FP32 com a normalização incorporada, quantiza com as
mesmas amostras do braço A (repetição 0 de cada tamanho) e avalia na validação nos modos B-emul e B-real.

Marca CHECK se a paridade ONNX FP32 × PyTorch falhar ou se a verificação A × B-emul falhar (ver `verify`);
A × B-real é resultado (núcleos INT8 do processador) e não bloqueia.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from quantcam import cli
from quantcam.data import ImageStore, load_manifest, normalize, to_unit_tensor
from quantcam.evaluate import binary_metrics, logit_mismatch, preds_frame
from quantcam.fakequant import folded_fp32
from quantcam.io import RunDir, cache_dir, clear_markers, is_done, mark, read_json, write_csv, write_json
from quantcam.layout import (arm_a_dir, arm_b_configs, arm_b_dir, arm_b_models_dir, calib_ids, fp32_dir, fp32_runs,
                             load_calib_sets, load_threshold)
from quantcam.models import build_model, load_weights
from quantcam.onnx_int8 import (ArrayReader, activation_scales, agreement, export_onnx, make_session, quantize_model,
                                real_kernel_report, run_session)


def scale_match(onnx_scales, arm_a_scales: dict) -> dict:
    """Para cada escala de ativação do ONNX, a diferença relativa até a escala mais próxima do braço A."""
    a = np.array(sorted({v[2] for m in arm_a_scales.values() for k, v in m.items()}), np.float64)
    o = np.array(sorted(set(onnx_scales)), np.float64)
    if a.size == 0 or o.size == 0:
        return {"n_onnx": int(o.size), "n_arm_a": int(a.size), "max_rel_diff": float("nan")}
    idx = np.clip(np.searchsorted(a, o), 1, len(a) - 1)
    nearest = np.where(np.abs(a[idx - 1] - o) <= np.abs(a[idx] - o), a[idx - 1], a[idx])
    rel = np.abs(nearest - o) / np.maximum(np.abs(o), 1e-30)
    return {"n_onnx": int(o.size), "n_arm_a": int(a.size), "max_rel_diff": float(rel.max()),
            "frac_within_1e-4": float(np.mean(rel < 1e-4))}


def verify(rep: dict, b: dict) -> dict:
    """Verificação de validade do braço A contra o B-emul (o mesmo INT8 implementado no ONNX Runtime).

    Estrutural: o mesmo número de tensores de ativação quantizados e escalas iguais até `scale_rel_max`.
    Comportamental: a discrepância entre as implementações, 1 − ρ(A, B-emul), não passa de `impl_rel_max`
    vezes o próprio efeito do INT8, 1 − ρ(FP32, A), com piso `impl_abs_floor`. Um limite absoluto de
    correlação reprovaria implementações corretas: escalas que diferem na sexta casa (calibração em GPU
    contra CPU) mudam o arredondamento de valores na fronteira, e o efeito cresce com a profundidade.
    """
    sm = rep["scale_match_vs_arm_a"]
    structural = sm["n_onnx"] == sm["n_arm_a"] and sm["max_rel_diff"] <= b["scale_rel_max"]
    impl = 1 - rep["A_x_emul"]["pearson_logits"] if "A_x_emul" in rep else float("nan")
    effect = 1 - rep["A_x_fp32"]["pearson_logits"]
    limit = max(b["impl_rel_max"] * effect, b["impl_abs_floor"])
    behavioral = bool(np.isfinite(impl) and impl <= limit)
    return {"ok": bool(structural and behavioral), "structural_ok": bool(structural), "behavioral_ok": behavioral,
            "impl_discrepancy": float(impl), "int8_effect": float(effect), "limit": float(limit),
            "ratio": float(impl / effect) if effect > 0 else float("nan")}


def main():
    """Exporta, quantiza e avalia cada modelo no ONNX Runtime e confere a equivalência com o braço A.

    Um modelo já completo é pulado, salvo com `--force`. Quando o modelo roda, a verificação é refeita por inteiro;
    por isso os marcadores antigos são apagados antes, para que um CHECK de execução anterior não sobre.
    """
    args = cli.parser(__doc__).parse_args()
    cfg, runs, logger, _ = cli.setup(args, "07_arm_b")
    b = cfg["arm_b"]
    torch.set_num_threads(b["threads"])
    man = load_manifest(runs, "tbx11k")
    man = man[man["excluded"] == 0]
    store = ImageStore(cache_dir(cfg), man, ["tbx11k"])
    val = man[man["split"] == "val"].sort_values("image_id")
    dev_ids = man[man["split"] == "dev"].sort_values("image_id")["image_id"].tolist()
    calib_sets = load_calib_sets(runs)
    for arch, seed in fp32_runs(cfg):
        configs = arm_b_configs(cfg, arch, seed)
        mdir = arm_b_models_dir(runs, arch, seed)
        if all(is_done(arm_b_dir(runs, c["rid"])) for c in configs) and is_done(mdir) and not args.force:
            logger.info(f"{arch}_s{seed}: braço B completo, pulando.")
            continue
        RunDir(mdir, cfg).start()
        clear_markers(mdir)
        thr = load_threshold(runs, arch, seed)
        model = load_weights(build_model(arch, pretrained=False), fp32_dir(runs, arch, seed) / "best.pt").eval()
        fp32_onnx = mdir / "model_fp32.onnx"
        if not fp32_onnx.exists() or args.force:
            export_onnx(folded_fp32(model), fp32_onnx, cfg["img_size"])
        with torch.no_grad():
            ref = model(normalize(to_unit_tensor(store.get(dev_ids[:32]), "cpu"))).reshape(-1).numpy()
        onnx_ref = run_session(make_session(fp32_onnx, "fp32", b["threads"]), store, dev_ids[:32])
        pm = logit_mismatch(ref, onnx_ref)
        parity = pm["rel_diff"]
        report = {"onnx_fp32_vs_torch_max_abs_diff": pm["max_abs_diff"], "onnx_fp32_logit_scale": pm["logit_scale"],
                  "onnx_fp32_vs_torch_rel_diff": parity, "onnx_parity_ok": parity < b["onnx_parity_tol"],
                  "sizes": {}}
        fp32_logits = pd.read_csv(fp32_dir(runs, arch, seed) / "eval" / "preds_val.csv").set_index("image_id").loc[val["image_id"], "logit"].to_numpy()
        logits_by = {}
        for size in cfg["calib"]["sizes"]:
            key = str(size)
            int8_path = mdir / f"model_int8_{size}.onnx"
            if not int8_path.exists() or args.force:
                ids = calib_ids(calib_sets, f"{key}_r0")
                quantize_model(fp32_onnx, int8_path, ArrayReader(store, ids, b["calib_batch"]), b)
            a_rid = [c for c in configs if c["key"] == key][0]["arm_a_rid"]
            a_logits = pd.read_csv(arm_a_dir(runs, a_rid) / "preds_val.csv").set_index("image_id").loc[val["image_id"], "logit"].to_numpy()
            rep = {"scale_match_vs_arm_a": scale_match(activation_scales(int8_path),
                                                       read_json(arm_a_dir(runs, a_rid) / "scales.json")),
                   "real_kernels": real_kernel_report(int8_path, b["threads"]),
                   "A_x_fp32": agreement(fp32_logits, a_logits, thr)}
            for c in [c for c in configs if c["key"] == key]:
                d = arm_b_dir(runs, c["rid"])
                if is_done(d) and not args.force:
                    logits = pd.read_csv(d / "preds_val.csv").set_index("image_id").loc[val["image_id"], "logit"].to_numpy()
                else:
                    run = RunDir(d, cfg).start()
                    logits = run_session(make_session(int8_path, c["mode"], b["threads"]), store, val["image_id"])
                    write_csv(preds_frame(val["image_id"], val["label"], logits, thr), d / "preds_val.csv")
                    m = binary_metrics(val["label"], logits, thr, cfg["ece_bins"])
                    m["agreement_vs_arm_a"] = agreement(a_logits, logits, thr)
                    run.metrics(m)
                    run.finish({"auroc": m["auroc"]})
                logits_by[(key, c["mode"])] = logits
                rep[f"A_x_{c['mode']}"] = agreement(a_logits, logits, thr)
            if (key, "emul") in logits_by and (key, "real") in logits_by:
                rep["emul_x_real"] = agreement(logits_by[(key, "emul")], logits_by[(key, "real")], thr)
            report["sizes"][key] = rep
            logger.info(f"{arch}_s{seed} tamanho {key}: A×emul {rep.get('A_x_emul')}, A×real {rep.get('A_x_real')}, "
                        f"núcleos INT8 {rep['real_kernels'].get('int8_kernel_ops')}")
        problems = []
        if not report["onnx_parity_ok"]:
            problems.append(f"paridade ONNX FP32 × PyTorch (relativa) {parity:.2e}")
        for key, rep in report["sizes"].items():
            rep["verification"] = verify(rep, b)
            if not rep["verification"]["ok"]:
                problems.append(f"tamanho {key}: {rep['verification']}")
        report["problems"] = problems
        write_json(mdir / "agreement.json", report)
        if problems:
            mark(mdir, "CHECK", {"problems": problems})
            logger.error(f"{arch}_s{seed}: CHECK: {problems}")
        mark(mdir, "DONE", {"problems": problems})


if __name__ == "__main__":
    main()
