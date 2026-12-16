"""TensorRT engines for compare.py: build one from an ONNX file, load it, run it.

An engine is the network compiled for THIS graphics card and this TensorRT version (half precision).
It only replaces the network itself; every model keeps its own pre- and post-processing. Engines are
written to runs/engines/<model name>.engine and built again only if that file is missing.

Needs the tensorrt package (pip install tensorrt-cu13) and a CUDA graphics card.
Not used directly: see `python -I compare.py build`.
"""
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
ENGINES = ROOT / "runs" / "engines"
LEVEL = 3               # TensorRT builder optimisation level (its default), the same for every model
_trt = None


def trt():
    """Import tensorrt once. torch is imported first so that its CUDA libraries are already loaded."""
    global _trt
    if _trt is None:
        try:
            import tensorrt
        except ImportError:
            raise SystemExit("TensorRT is not installed: .venv\\Scripts\\python.exe -m pip install tensorrt-cu13")
        if not torch.cuda.is_available():
            raise SystemExit("TensorRT needs a CUDA graphics card")
        _trt = tensorrt
        _trt.LOG = tensorrt.Logger(tensorrt.Logger.ERROR)
    return _trt


def build(onnx, engine, shape=None):
    """ONNX file -> engine file, half precision. shape: the input shape, needed only if the ONNX file
    leaves it open (BIT armor-ulm). Returns the seconds it took."""
    t, t0 = trt(), time.perf_counter()
    builder = t.Builder(t.LOG)
    network = builder.create_network(0)
    parser = t.OnnxParser(network, t.LOG)
    if not parser.parse(Path(onnx).read_bytes()):             # bytes: TensorRT cannot open non-English paths
        raise RuntimeError(f"{Path(onnx).name}: " + "; ".join(parser.get_error(i).desc() for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_flag(t.BuilderFlag.FP16)
    config.builder_optimization_level = LEVEL
    cache_file = ENGINES / "timing.cache"                     # layer timings measured before: later builds are faster
    cache = config.create_timing_cache(cache_file.read_bytes() if cache_file.exists() else b"")
    config.set_timing_cache(cache, ignore_mismatch=True)
    inp = network.get_input(0)
    if any(d < 0 for d in inp.shape):
        if shape is None:
            raise RuntimeError(f"{Path(onnx).name}: the input size is open ({tuple(inp.shape)}); give a shape")
        profile = builder.create_optimization_profile()
        profile.set_shape(inp.name, tuple(shape), tuple(shape), tuple(shape))
        config.add_optimization_profile(profile)
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError(f"{Path(onnx).name}: TensorRT could not build an engine")
    ENGINES.mkdir(parents=True, exist_ok=True)
    Path(engine).write_bytes(bytes(data))
    cache_file.write_bytes(bytes(config.get_timing_cache().serialize()))
    return time.perf_counter() - t0


class Engine:
    """A loaded engine. Call it from one thread at a time."""

    def __init__(self, path):
        t = trt()
        self.engine = t.Runtime(t.LOG).deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"{path}: could not load (built with another TensorRT version or graphics card? delete it)")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == t.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == t.TensorIOMode.OUTPUT]
        self.names, self.out = names, None
        kinds = {t.DataType.FLOAT: torch.float32, t.DataType.HALF: torch.float16, t.DataType.INT32: torch.int32,
                 t.DataType.INT64: torch.int64, t.DataType.BOOL: torch.bool, t.DataType.UINT8: torch.uint8}
        self.dtype = {n: kinds[self.engine.get_tensor_dtype(n)] for n in names}

    def torch(self, x):
        """x: input tensor or array (N, 3, H, W) -> list of output tensors on the graphics card.
        The outputs are reused by the next call: copy them if you keep them."""
        name = self.inputs[0]
        x = torch.as_tensor(x).to("cuda", self.dtype[name]).contiguous()
        if self.out is None:                                  # first call: fix the input size, make room for the outputs
            self.ctx.set_input_shape(name, tuple(x.shape))
            self.out = {n: torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.dtype[n], device="cuda") for n in self.outputs}
        where = {name: x.data_ptr(), **{n: o.data_ptr() for n, o in self.out.items()}}
        if not self.ctx.execute_v2([where[n] for n in self.names]):
            raise RuntimeError("TensorRT failed to run the engine")
        return [self.out[n] for n in self.outputs]

    def __call__(self, x):
        """Like an OpenVINO compiled model: x (numpy) -> list of float32 numpy outputs."""
        return [o.float().cpu().numpy() for o in self.torch(x)]


class LazyEngine:
    """Stands in for an open-source model's OpenVINO network. The engine is built on the first call
    if its file is missing, because only then is the input size known."""

    def __init__(self, onnx, name):
        self.onnx, self.path, self.engine = Path(onnx), ENGINES / f"{name}.engine", None

    def __call__(self, x):
        if self.engine is None:
            if not self.path.exists():
                print(f"  building {self.path.name} from {self.onnx.name} ...", flush=True)
                print(f"  built {self.path.name} in {build(self.onnx, self.path, np.shape(x)):.0f} s", flush=True)
            self.engine = Engine(self.path)
        return self.engine(x)


class OursEngine:
    """Stands in for one of our networks inside tools/sota_compare.py's Ours: the engine computes the
    raw output, our own decode() turns it into plates as before."""

    def __init__(self, net, run, size):
        self.net, onnx, path = net, ENGINES / f"{run}.onnx", ENGINES / f"{run}.engine"
        if not path.exists():
            ENGINES.mkdir(parents=True, exist_ok=True)
            print(f"  building {path.name} ...", flush=True)
            device = next(net.parameters()).device
            torch.onnx.export(net.cpu().float().eval(), torch.zeros(1, 3, size, size), str(onnx),
                              input_names=["x"], output_names=["out"], opset_version=17, dynamo=False)
            net.to(device)
            print(f"  built {path.name} in {build(onnx, path):.0f} s", flush=True)
        self.engine = Engine(path)

    def __call__(self, x):
        return self.engine.torch(x)[0].float()

    def decode(self, raw, floor):
        return self.net.decode(raw, floor)
