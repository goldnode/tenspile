# Changelog

## 0.1.2

- **Closer to the original at the same size, with an importance matrix that says which inputs move together.** Numbers in IQ4_NL and Q2_0 are then rounded so that
  their errors cancel. Llama 3.2 1B in IQ4_NL came out a third closer to the original, and took 9 seconds in place of 17. tenspile sees it in the
  matrix by itself.
- **Q2_0 uses an importance matrix**, which makes it a usable 2-bit format. Before, the matrix made no difference to it.
- `--meta` takes numbers with decimals: `general.sampling.temp=f32:0.7`.
- The Linux packages have manual pages: `man tenspile`, `man tenspile-make` and `man tenspile-plan`.
- `tenspile --version` prints the name and the version alone, without "(goldnode)" after them.

## 0.1.1

- **A line in a recipe that matches nothing in the model is pointed out.** Before, a name typed wrong was ignored, and that part of the model
  got the default format.
- There are packages for apt, dnf and zypper at [packages.goldnode.org](https://packages.goldnode.org/).

## 0.1.0

The first release. tenspile makes GGUF files from the original models on Hugging Face, with the number format of each tensor chosen by
a recipe:

- `tenspile make` writes the file, and `tenspile plan` shows what a recipe would give without writing anything.
- The model can be a folder on your computer or a name on Hugging Face, which it downloads for you.
- Importance matrices are used where a format can use one.
