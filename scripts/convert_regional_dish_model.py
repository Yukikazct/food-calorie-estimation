"""Specialize the authors' frozen Taiwanese-Food-101 graph for local OpenCV inference."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageOps

from prepare_dishseg_pilot import ROOT, digest_file

MODEL = ROOT / "models/taiwan-food-101"
PUBLISHED = "34e96a6b042b7b69fd3a11ab703397fea1c32dac3c53085fc7cec5391ffe9b3f"
LABELS = "7a141d9931fdaabb84427aa276d49e137ac59c8ffd04d6e084ebe37cd25bd8eb"


def inference_graph(tf, graph):
    """Resolve the released Keras inference branch, retaining the original softmax over 202 names."""
    nodes = {node.name: node for node in graph.node}
    if (nodes["input_1"].attr["shape"].shape.dim[1].size != 299 or
            list(tf.make_ndarray(nodes["dense_1/kernel"].attr["value"].tensor).shape) != [2048, 202]):
        raise ValueError("Unexpected input dimensions or classifier")
    output = tf.compat.v1.GraphDef()
    resolved = {}

    def constant(name, value):
        result = output.node.add(name=name, op="Const")
        tensor = tf.make_tensor_proto(value)
        result.attr["dtype"].type = tensor.dtype
        result.attr["value"].tensor.CopyFrom(tensor)
        return name

    def visit(name):
        if name in resolved:
            return resolved[name]
        node = nodes[name]
        if node.op in ("Identity", "Switch"):
            result = visit(node.input[0])
        elif node.op == "Merge":
            if node.name.startswith("batch_normalization_"):
                source = nodes[node.input[0]]
                if source.op != "FusedBatchNorm" or source.attr["is_training"].b:
                    raise ValueError("Batch normalization does not use frozen moving statistics")
            elif node.name != "dropout_1/cond/Merge" or node.input[0] != "dropout_1/cond/Switch_1":
                raise ValueError("Unexpected training control flow")
            result = visit(node.input[0])
        elif node.op == "Fill":
            shape, value = (tf.make_ndarray(nodes[k].attr["value"].tensor) for k in node.input)
            result = constant(name, np.full(shape, value, dtype=np.float32))
        elif name == "flatten_1/stack":
            result = constant(name, np.array([-1, 2048], dtype=np.int32))
        else:
            inputs = [visit(k) for k in node.input if not k.startswith("^")]
            copy = output.node.add()
            copy.CopyFrom(node)
            del copy.input[:]
            copy.input.extend(inputs)
            result = copy.name
        resolved[name] = result
        return result

    visit("dense_1/Softmax")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=MODEL)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    if args.evidence.exists():
        parser.error("Use a new evidence path")
    directory = args.directory
    source = directory / "FoodRecognizeModel.pb"
    if digest_file(source) != PUBLISHED or digest_file(directory/"labels.json") != LABELS:
        raise ValueError("The published graph or label order differs")
    import tensorflow as tf  # Only needed to convert and check against the original graph.
    graph = tf.compat.v1.GraphDef.FromString(source.read_bytes())
    with tf.Graph().as_default() as reference:
        tf.import_graph_def(graph, name="")
    config = tf.compat.v1.ConfigProto(intra_op_parallelism_threads=3, inter_op_parallelism_threads=1)
    config.graph_options.rewrite_options.disable_meta_optimizer = True
    cv2.setNumThreads(3)
    photos = sorted((ROOT/"data/raw/chinese_public_examples_v1").glob("*.jpg"))
    photos += sorted((ROOT/"data/raw/dfood_tj_v3/portion_food_v1/photos").glob("*.png"))[:3]
    if len(photos) < 2:
        raise ValueError("Need independent input photos for conversion parity")
    rows = []
    with TemporaryDirectory(dir=directory) as staging:
        graph_path = Path(staging)/"inference.pb"
        graph_path.write_bytes(inference_graph(tf, graph).SerializeToString(deterministic=True))
        net = cv2.dnn.readNetFromTensorflow(str(graph_path))
        with tf.compat.v1.Session(graph=reference, config=config) as session:
            for path in photos:
                with Image.open(path) as im:
                    view = ImageOps.exif_transpose(im).convert("RGB").resize((299, 299), Image.Resampling.BILINEAR)
                pixels = np.asarray(view, dtype=np.float32)/255
                truth = session.run("dense_1/Softmax:0", feed_dict={"input_1:0":pixels[None]})[0]
                net.setInput(pixels.transpose(2, 0, 1)[None])
                actual = net.forward().reshape(-1)
                if actual.shape != (202,) or not np.allclose(actual, truth, atol=3e-5, rtol=2e-4):
                    raise ValueError("The converted graph differs from upstream inference")
                rows.append({"photo":digest_file(path), "maximum_difference":float(np.max(np.abs(truth-actual)))})
        converted_sha = digest_file(graph_path)
        graph_path.replace(directory/"inference.pb")
    result = {"source_sha256":PUBLISHED, "labels_sha256":LABELS, "converted_sha256":converted_sha,
              "tensorflow":tf.__version__, "opencv":cv2.__version__, "photos":rows,
              "source":"https://github.com/106368015AlvinYang/Taiwanese-Food-101/tree/b4e94f05d128f94ba7efbc55e780214284c84c93",
              "input":"299x299 bilinear RGB divided by 255, Android demo graph. These comparisons verify conversion only."}
    args.evidence.parent.mkdir(parents=True,exist_ok=True)
    args.evidence.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
