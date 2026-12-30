# Changelog

## 0.1.0

The first release. tenspile makes GGUF files from the original models on Hugging Face, with the number format of each tensor chosen by
a recipe:

- `tenspile make` writes the file, and `tenspile plan` shows what a recipe would give without writing anything.
- The model can be a folder on your computer or a name on Hugging Face, which it downloads for you.
- Importance matrices are used where a format can use one.
