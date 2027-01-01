# tenspile

Makes GGUF files from the original models on Hugging Face, with a format of your choice for each part of the model.

```bash
tenspile make Q6_K google/gemma-4-E2B-it gemma.gguf
```

That downloads the model if you don't have it, and makes a file that works in any program that reads GGUF. You don't need Python or a
graphics card.

You can give the whole model one format, as above, or write a *recipe* that says which parts get which. Some parts of a model matter much
more than others, so a good mix can be smaller and closer to the original at the same time.

## Installing

Download the file for your system from the [releases page](https://github.com/goldnode/tenspile/releases), unpack it, and put `tenspile`
somewhere on your PATH. There are builds for Linux, Windows and Macs.

On Linux you can also use apt, dnf or zypper, so it's updated with the rest of your system. Add the repository as
[packages.goldnode.org](https://packages.goldnode.org/) shows, and install `tenspile`.

Or build it with [Rust](https://rustup.rs):

```bash
cargo install tenspile
```

If you'd rather work in Python, [tenspile for Python](https://github.com/tenslib/tenspile-python) (`pip install tenspile`) makes the same files.

## Recipes

A recipe is a short text file:

```text
# mix.recipe
default = Q6_K                  # everything that no other line names
token_embd = IQ4_XS             # the token embeddings
attn_v = Q8_0                   # a part of every block (layer)
ffn_down @ 0-3,30-34 = Q5_K     # the same, but only in some blocks
```

If more than one line fits a tensor, the first one is used. The names are the ones tensors have in a GGUF file, without the
`blk.N.` in front or the `.weight` at the end. Norms and other small tensors are always kept in F32.

To see what a recipe gives you before making anything:

```bash
tenspile plan mix.recipe google/gemma-4-E2B-it
```

Then make it:

```bash
tenspile make mix.recipe google/gemma-4-E2B-it mix.gguf
```

A few formats need rows of a certain length. Where a tensor's rows don't fit, the nearest format that does is used, and `plan` shows you
what you'll really get. It also warns you about a line that doesn't match anything, which is usually a typing mistake. A line `file_type = Q4_K_M` sets what other programs show as the file's type.

## Importance matrices

The smaller formats keep more of a model if they know which numbers matter most. That's what an importance matrix is for:

```bash
tenspile make mix.recipe google/gemma-4-E2B-it mix.gguf --imatrix imatrix.gguf
```

tenspile uses them but doesn't make them. You can make one with llama.cpp's `llama-imatrix`, or use one that somebody has published for that
model. IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS can't be made without one, and Q2_0 isn't much use without one.

Some of the importance matrices [goldnode](https://huggingface.co/goldnode) publishes hold something extra: which of a model's inputs tend to move together. With that, tenspile
rounds each number in IQ4_NL and Q2_0 to make up for the errors it has already made in the row, so that they cancel out when the model runs. There's nothing to
switch on. The files come out closer to the original at the same size, and it's no slower. Other programs just ignore the extra part.

## Models

The model can be a folder, or a name on Hugging Face. Downloads go in Hugging Face's own cache, so other programs can use them
too. `google/gemma-4-E2B-it@<revision>` gets one particular version. For a model that asks you to accept its terms, do that on its page first, and
sign in with `hf auth login` or set `HF_TOKEN`.

It has to be an original model, in F32, F16 or BF16. tenspile won't start from a file that's already been quantised, because the losses
would add up. It knows the kinds of model that [tenslib](https://github.com/tenslib/tenslib) can read from a folder.

## Your name on it

`--meta` adds details to the file's header, which some programs show in their lists of models:

```bash
tenspile make mix.recipe google/gemma-4-E2B-it mix.gguf \
  --meta "general.name=Gemma 4 E2B, my mix" \
  --meta "general.quantized_by=put your name here"
```

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. The licences of the libraries in the program are in [THIRD-PARTY-LICENSES.txt](THIRD-PARTY-LICENSES.txt).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
