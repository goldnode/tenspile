"""Writes a very small model as Hugging Face has them, a Llama of one block with random weights: small_model.py FOLDER.

For trying the program where there is no model (packaging/smoke-test.sh). tests/make.rs writes the same kind of model for itself."""
import json, os, random, struct, sys

folder = sys.argv[1]
os.makedirs(folder, exist_ok=True)
config = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 256, "intermediate_size": 256, "num_hidden_layers": 1,
          "num_attention_heads": 4, "num_key_value_heads": 4, "vocab_size": 32, "rms_norm_eps": 1e-5, "max_position_embeddings": 128,
          "rope_theta": 10000.0, "tie_word_embeddings": False}
with open(os.path.join(folder, "config.json"), "w") as f:
    json.dump(config, f)
# tokenizer.model, a protobuf message: each piece is its field 1, with a text (1), a score (2) and a kind (3: 2 unknown, 3 control, 1 normal).
with open(os.path.join(folder, "tokenizer.model"), "wb") as f:
    for i in range(32):
        text = {0: b"<unk>", 1: b"<s>", 2: b"</s>"}.get(i, bytes([ord("a") + i - 3]))
        piece = b"\x0a" + bytes([len(text)]) + text + b"\x15" + struct.pack("<f", -i) + b"\x18" + bytes([{0: 2, 1: 3, 2: 3}.get(i, 1)])
        f.write(b"\x0a" + bytes([len(piece)]) + piece)
shapes = {"model.embed_tokens": [32, 256], "lm_head": [32, 256], "model.norm": [256]}
for part in ("input_layernorm", "post_attention_layernorm"):
    shapes["model.layers.0." + part] = [256]
for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj", "mlp.up_proj"):
    shapes["model.layers.0." + part] = [256, 256]
values = random.Random(1)
header, data = {}, bytearray()
for name, shape in shapes.items():
    start, count = len(data), shape[0] * (shape[1] if len(shape) == 2 else 1)
    data += struct.pack("<%df" % count, *(values.uniform(-0.5, 0.5) for _ in range(count)))
    header[name + ".weight"] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(data)]}
header = json.dumps(header).encode()
with open(os.path.join(folder, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(header)) + header + data)
