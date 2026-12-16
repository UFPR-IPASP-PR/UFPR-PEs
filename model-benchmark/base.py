import ast
import importlib
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "output"
MODELS_DIR = HERE.parent / "models"

CROP_SIZE = 112


def l2_normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class FaceEncoder:
    name = None
    dim = 512
    channel_order = "RGB"
    norm_range = "[-1,1]"
    needs_keypoints = False
    kind = "identity"
    conda_env = "ufpr_pes"
    requires_weights = False

    def stamp(self):
        raise NotImplementedError

    def embed(self, crops, keypoints=None):
        raise NotImplementedError

    def _order(self, crops):
        if self.channel_order == "BGR":
            return [np.ascontiguousarray(c[:, :, ::-1]) for c in crops]
        return crops

    def _batch(self, crops):
        lote = np.stack(self._order(crops)).astype(np.float32)
        if self.norm_range == "[0,1]":
            lote = lote / 255.0
        else:
            lote = (lote - 127.5) / 127.5
        return np.ascontiguousarray(np.transpose(lote, (0, 3, 1, 2)))


# Descoberta automatica de modelos: qualquer arquivo .py nesta pasta que
# definir uma subclasse de FaceEncoder com `name = "..."` e registrado sem
# precisar editar este arquivo. Para isso funcionar em qualquer ambiente
# conda, todo wrapper de modelo PRECISA manter seus imports de topo de
# arquivo baratos (numpy, pathlib, base, faces) e so importar frameworks
# pesados (torch, onnxruntime, insightface, transformers, ...) dentro de
# __init__ — e o que torna seguro importar o modulo so para inspecionar a
# classe, mesmo sem o framework daquele modelo instalado.
_REGISTRY = None
_DISCOVERY_ERRORS = None


def _looks_like_encoder_module(path):
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, UnicodeDecodeError, OSError):
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id == "FaceEncoder":
                return True
            if isinstance(base, ast.Attribute) and base.attr == "FaceEncoder":
                return True
    return False


def _discover():
    global _REGISTRY, _DISCOVERY_ERRORS
    if _REGISTRY is not None:
        return _REGISTRY

    registry = {}
    errors = {}
    for path in sorted(HERE.glob("*.py")):
        if path.name == "base.py" or not _looks_like_encoder_module(path):
            continue
        stem = path.stem
        try:
            module = importlib.import_module(stem)
        except Exception as exc:
            errors[stem] = str(exc)
            continue
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if not (issubclass(cls, FaceEncoder) and cls is not FaceEncoder
                    and cls.__module__ == module.__name__
                    and getattr(cls, "name", None)):
                continue
            if cls.name in registry and registry[cls.name] is not cls:
                raise RuntimeError(
                    f"nome de modelo duplicado {cls.name!r}: definido em "
                    f"{registry[cls.name].__module__}.py e em "
                    f"{cls.__module__}.py")
            registry[cls.name] = cls

    _REGISTRY = registry
    _DISCOVERY_ERRORS = errors
    return registry


def available_models(kind=None):
    registry = _discover()
    nomes = (nome for nome, cls in registry.items()
            if kind is None or cls.kind == kind)
    return sorted(nomes)


def build_encoder(name, weights=None, gpu=0, verbose=True):
    registry = _discover()
    if name not in registry:
        raise ValueError(
            f"modelo desconhecido: {name} (use um de: "
            f"{', '.join(sorted(registry)) or 'nenhum encontrado'})")
    return registry[name](weights=weights, gpu=gpu, verbose=verbose)


def part_pattern(model, tag, shard):
    return f"{model}_{tag}_s{shard}_*.npz"


def part_path(out_dir, model, tag, shard, part):
    return Path(out_dir) / f"{model}_{tag}_s{shard}_{part:04d}.npz"


def failures_path(out_dir, model, tag, shard):
    return Path(out_dir) / f"{model}_{tag}_s{shard}_failures.jsonl"


def existing_parts(out_dir, model, tag, shard):
    return sorted(Path(out_dir).glob(part_pattern(model, tag, shard)))


def done_keys(out_dir, model, tag, shard):
    done = set()
    for path in existing_parts(out_dir, model, tag, shard):
        with np.load(path, allow_pickle=False) as data:
            done.update(str(k) for k in data["keys"])
    return done


def save_part(out_dir, model, tag, shard, part, keys, embeddings, stamp):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    destino = part_path(out_dir, model, tag, shard, part)
    payload = {
        "keys": np.array(keys, dtype=np.str_),
        "embeddings": np.asarray(embeddings, dtype=np.float32),
        "stamp": np.array(json.dumps(stamp, ensure_ascii=False), dtype=np.str_),
    }
    fd, tmp = tempfile.mkstemp(dir=str(destino.parent), suffix=".tmp")
    with os.fdopen(fd, "wb") as fh:
        np.savez(fh, **payload)
    os.replace(tmp, destino)
    return destino


def append_failures(out_dir, model, tag, shard, failures):
    if not failures:
        return
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(failures_path(out_dir, model, tag, shard), "a") as fh:
        for key, message in failures:
            fh.write(json.dumps({"key": key, "error": message},
                                ensure_ascii=False) + "\n")
            fh.flush()


def merge_parts(out_dir, model, tag, destino):
    partes = sorted(Path(out_dir).glob(f"{model}_{tag}_s*_*.npz"))
    if not partes:
        raise FileNotFoundError(
            f"nenhuma parte encontrada para {model}/{tag} em {out_dir}")

    stamps = set()
    criados = set()
    keys = []
    blocos = []
    vistos = set()
    for parte in partes:
        with np.load(parte, allow_pickle=False) as data:
            s = json.loads(str(data["stamp"]))
            criados.add(s.pop("created_at", None))
            stamps.add(json.dumps(s, ensure_ascii=False, sort_keys=True))
            k = [str(x) for x in data["keys"]]
            e = data["embeddings"]
        manter = [i for i, chave in enumerate(k) if chave not in vistos]
        vistos.update(k)
        if manter:
            keys.extend(k[i] for i in manter)
            blocos.append(e[manter])

    if len(stamps) > 1:
        raise RuntimeError(
            "as partes foram geradas por configuracoes diferentes; nao da para "
            f"juntar:\n" + "\n".join(sorted(stamps)))

    matriz = np.concatenate(blocos) if blocos else np.zeros((0, 512), np.float32)
    stamp = json.loads(stamps.pop())
    criados.discard(None)
    if criados:
        stamp["created_at"] = min(criados)
    stamp["merged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    stamp["n"] = len(keys)

    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "wb") as fh:
        np.savez(
            fh,
            keys=np.array(keys, dtype=np.str_),
            embeddings=matriz,
            stamp=np.array(json.dumps(stamp, ensure_ascii=False), dtype=np.str_),
        )
    return destino, len(keys), len(partes)


def load_embeddings(path, expect_model=None):
    with np.load(path, allow_pickle=False) as data:
        keys = [str(k) for k in data["keys"]]
        matriz = data["embeddings"]
        stamp = json.loads(str(data["stamp"]))
    if expect_model is not None and stamp.get("model") != expect_model:
        raise RuntimeError(
            f"{path} foi gerado por {stamp.get('model')}, e o estagio pediu "
            f"{expect_model}: espacos de embedding diferentes, o cosseno entre "
            f"eles e ruido")
    return keys, matriz, stamp


def _cli():
    if len(sys.argv) < 2:
        raise SystemExit("uso: python base.py list [kind] | meta <modelo> <atributo>")
    comando = sys.argv[1]
    if comando == "list":
        kind = sys.argv[2] if len(sys.argv) > 2 else None
        print(" ".join(available_models(kind=kind)))
    elif comando == "meta":
        registry = _discover()
        if sys.argv[2] not in registry:
            raise SystemExit(f"modelo desconhecido: {sys.argv[2]} (use um de: "
                             f"{', '.join(sorted(registry))})")
        print(getattr(registry[sys.argv[2]], sys.argv[3]))
    else:
        raise SystemExit(f"comando desconhecido: {comando} (use list ou meta)")


if __name__ == "__main__":
    # Reimporta como "base" (em vez de "__main__") para que a FaceEncoder
    # usada aqui seja a mesma classe que os wrappers de modelo veem via
    # `from base import FaceEncoder` — senao issubclass() nunca bate.
    import base as _self
    _self._cli()
