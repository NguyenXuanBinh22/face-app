"""
Gỡ QDQ (QuantizeLinear/DequantizeLinear) của model W8A16 -> ONNX FP32 thuần,
để onnx2tf convert sang TFLite chạy GPU (GPU delegate không chạy QDQ/INT16).

- DQ/Q có input là hằng số (weight/bias) -> fold thành hằng số float.
- DQ/Q trên activation (input runtime) -> passthrough (bỏ fake-quant), giữ giá trị float.
Lặp đến khi không còn Q/DQ. Sau đó verify riêng bằng onnxruntime.
"""
import sys
import numpy as np
import onnx
import onnx_graphsurgeon as gs

SRC = sys.argv[1] if len(sys.argv) > 1 else r".tflite_convert/model_sim.onnx"
DST = sys.argv[2] if len(sys.argv) > 2 else r".tflite_convert/model_fp32.onnx"


def reshape_for(v, axis, ndim):
    if np.ndim(v) == 0:
        return v
    shape = [1] * ndim
    shape[axis] = v.shape[0]
    return v.reshape(shape)


graph = gs.import_onnx(onnx.load(SRC))

while True:
    progressed = False
    for node in list(graph.nodes):
        if node.op not in ("QuantizeLinear", "DequantizeLinear"):
            continue
        ins = node.inputs
        x = ins[0]
        scale = ins[1] if len(ins) > 1 else None
        zp = ins[2] if len(ins) > 2 else None
        out = node.outputs[0]
        axis = int(node.attrs.get("axis", 1))

        x_const = isinstance(x, gs.Constant)
        s_const = scale is None or isinstance(scale, gs.Constant)
        z_const = zp is None or isinstance(zp, gs.Constant)

        if x_const and s_const and z_const:
            xv = x.values
            sv = scale.values if scale is not None else np.float32(1.0)
            zv = zp.values if zp is not None else None
            if node.op == "QuantizeLinear":
                srs = reshape_for(sv, axis, xv.ndim)
                y = np.round(xv / srs)
                if zv is not None:
                    y = y + reshape_for(zv, axis, xv.ndim)
                dt = zp.values.dtype if zp is not None else np.uint8
                info = np.iinfo(dt)
                y = np.clip(y, info.min, info.max).astype(dt)
            else:  # DequantizeLinear
                xf = xv.astype(np.float32)
                if zv is not None:
                    xf = xf - reshape_for(zv.astype(np.float32), axis, xv.ndim)
                srs = reshape_for(sv.astype(np.float32), axis, xv.ndim)
                y = (xf * srs).astype(np.float32)
            y = np.ascontiguousarray(np.asarray(y))
            newc = gs.Constant(out.name + "_folded", y)
            for cons in list(out.outputs):
                for i, t in enumerate(cons.inputs):
                    if t is out:
                        cons.inputs[i] = newc
            for i, go in enumerate(graph.outputs):
                if go is out:
                    graph.outputs[i] = newc
            node.outputs.clear()
            progressed = True
        else:
            # activation: passthrough input -> các consumer của output
            for cons in list(out.outputs):
                for i, t in enumerate(cons.inputs):
                    if t is out:
                        cons.inputs[i] = x
            for i, go in enumerate(graph.outputs):
                if go is out:
                    graph.outputs[i] = x
            node.outputs.clear()
            progressed = True
    graph.cleanup().toposort()
    if not progressed:
        break

onnx.save(gs.export_onnx(graph), DST)
left = [n.op for n in graph.nodes if n.op in ("QuantizeLinear", "DequantizeLinear")]
print("Saved", DST, "| Q/DQ còn lại:", len(left), "| outputs:", [o.name for o in graph.outputs])
