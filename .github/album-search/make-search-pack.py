#!/usr/bin/env python3
import argparse
import pathlib
import re
import struct

import numpy as np

USAGE = """Makes the two model files of album's search pack from Google's SigLIP 2 B/32 256 checkpoint and
the Gemma tokenizer, both on Google's public storage:

  https://storage.googleapis.com/big_vision/siglip2/siglip2_b32_256.npz
  https://storage.googleapis.com/big_vision/gemma_tokenizer.model

Weights are stored on 8 bits with a scale per output, and the vocabulary keeps the pieces written
in lower-case Latin letters. This is a copy of vk-album's
scripts/make-search-pack.py."""

F32, PANEL8, ROWS8, VOCABULARY = range(4)
LANES = 16
ALIGN = 64
LATIN = re.compile(r"^[\u2581\u0020-\u024f\u2010-\u2026\u20ac]+$")
UNKNOWN, BYTE = 2, 6


def scaled(matrix):
	scale = np.abs(matrix).max(axis=1) / 127
	scale[scale == 0] = 1
	return scale.astype("<f4"), np.clip(np.round(matrix / scale[:, None]), -127, 127).astype(np.int8)


class Writer:
	def __init__(self):
		self.entries = []

	def add(self, name, kind, rows, cols, *parts):
		self.entries.append((name, kind, rows, cols, b"".join(part.tobytes() for part in parts)))

	def plain(self, name, values):
		values = np.asarray(values, "<f4")
		self.add(name, F32, *(values.shape if values.ndim == 2 else (1, values.size)), values)

	def dense(self, name, kernel, bias):
		matrix = kernel.T
		assert matrix.shape[0] % LANES == 0
		scale, quantised = scaled(matrix)
		panels = quantised.reshape(-1, LANES, matrix.shape[1]).transpose(0, 2, 1)
		self.add(name, PANEL8, *matrix.shape, scale, np.ascontiguousarray(panels))
		self.plain(name + ".bias", bias.reshape(-1))

	def rows(self, name, matrix):
		scale, quantised = scaled(matrix)
		self.add(name, ROWS8, *matrix.shape, scale, quantised)

	def save(self, path):
		at = 16 + 56 * len(self.entries)
		head = struct.pack("<8sII", b"ALBSRCH1", len(self.entries), 0)
		body = b""
		blocks = []
		for name, kind, rows, cols, data in self.entries:
			at += -at % ALIGN
			head += struct.pack("<32sIIIIQ", name.encode(), kind, rows, cols, 0, at)
			blocks.append((at, data))
			at += len(data)
		with open(path, "wb") as out:
			out.write(head)
			for offset, data in blocks:
				out.write(b"\0" * (offset - out.tell()))
				out.write(data)
		print(f"{path}: {at / 1e6:.1f} MB")


def attention(out, name, weights, at=...):
	for short, key in (("q", "query"), ("k", "key"), ("v", "value")):
		out.dense(f"{name}.{short}", weights[f"{key}/kernel"][at].reshape(768, 768), weights[f"{key}/bias"][at])
	out.dense(f"{name}.o", weights["out/kernel"][at].reshape(768, 768), weights["out/bias"][at])


def under(weights, prefix):
	return {key[len(prefix):]: weights[key] for key in weights.files if key.startswith(prefix)}


def tower(out, weights, prefix):
	blocks = under(weights, prefix + "encoderblock/")
	for i in range(12):
		for n in (0, 1):
			out.plain(f"{i}.norm{n}", np.stack([blocks[f"LayerNorm_{n}/scale"][i], blocks[f"LayerNorm_{n}/bias"][i]]))
			out.dense(f"{i}.mlp{n}", blocks[f"MlpBlock_0/Dense_{n}/kernel"][i], blocks[f"MlpBlock_0/Dense_{n}/bias"][i])
		head = "MultiHeadDotProductAttention_0/"
		attention(out, str(i), {k[len(head):]: v for k, v in blocks.items() if k.startswith(head)}, i)
	out.plain("norm", np.stack([weights[prefix + "encoder_norm/scale"], weights[prefix + "encoder_norm/bias"]]))


def varint(data, at):
	value = shift = 0
	while True:
		byte = data[at]
		at += 1
		value |= (byte & 0x7F) << shift
		shift += 7
		if byte < 0x80:
			return value, at


def fields(data):
	at = 0
	while at < len(data):
		key, at = varint(data, at)
		if key & 7 == 0:
			value, at = varint(data, at)
		elif key & 7 == 2:
			size, at = varint(data, at)
			value, at = data[at:at + size], at + size
		else:
			size = 4 if key & 7 == 5 else 8
			value, at = data[at:at + size], at + size
		yield key >> 3, value


def pieces(path):
	for field, message in fields(path.read_bytes()):
		if field == 1:
			piece = dict(fields(message))
			yield piece[1].decode(), struct.unpack("<f", piece.get(2, b"\0" * 4))[0], piece.get(3, 1)


def main():
	parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("weights", type=pathlib.Path)
	parser.add_argument("tokenizer", type=pathlib.Path)
	parser.add_argument("out", type=pathlib.Path)
	options = parser.parse_args()
	options.out.mkdir(parents=True, exist_ok=True)
	weights = np.load(options.weights, allow_pickle=False)

	image = Writer()
	image.dense("patch", weights["params/img/embedding/kernel"].reshape(-1, 768), weights["params/img/embedding/bias"])
	image.plain("positions", weights["params/img/pos_embedding"][0])
	tower(image, weights, "params/img/Transformer/")
	head = under(weights, "params/img/MAPHead_0/")
	image.plain("probe", head["probe"].reshape(-1))
	attention(image, "pool", under(weights, "params/img/MAPHead_0/MultiHeadDotProductAttention_0/"))
	image.plain("pool.norm", np.stack([head["LayerNorm_0/scale"], head["LayerNorm_0/bias"]]))
	for n in (0, 1):
		image.dense(f"pool.mlp{n}", head[f"MlpBlock_0/Dense_{n}/kernel"], head[f"MlpBlock_0/Dense_{n}/bias"])
	image.save(options.out / "siglip2-image.album")

	kept = [
		(i, text, score, kind) for i, (text, score, kind) in enumerate(pieces(options.tokenizer))
		if i in (0, 1) or kind in (UNKNOWN, BYTE) or (kind == 1 and LATIN.match(text) and text == text.lower())
	]
	assert [i for i, *_ in kept[:2]] == [0, 1]
	text = Writer()
	vocabulary = b"".join(struct.pack("<fBB", s, k, len(t.encode())) + t.encode() for _, t, s, k in kept)
	text.add("vocabulary", VOCABULARY, len(kept), len(vocabulary), np.frombuffer(vocabulary, np.uint8))
	text.rows("tokens", weights["params/txt/Embed_0/embedding"][[i for i, *_ in kept]])
	text.plain("positions", weights["params/txt/pos_embedding"][0])
	tower(text, weights, "params/txt/Encoder_0/")
	text.dense("head", weights["params/txt/head/kernel"], weights["params/txt/head/bias"])
	text.save(options.out / "siglip2-text.album")
	print(f"{len(kept)} pieces of the vocabulary kept")


main()
