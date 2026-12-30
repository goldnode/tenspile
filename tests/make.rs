//! The program itself, run as people run it on a very small model: what `plan` says, the file `make` writes, and what is
//! refused. The release workflow runs it on each finished download too (the binary that `TENSPILE` names).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The program under test.
fn tenspile(arguments: &[&str]) -> Output {
    let program = std::env::var_os("TENSPILE").unwrap_or_else(|| env!("CARGO_BIN_EXE_tenspile").into());
    Command::new(program).args(arguments).output().expect("the program starts")
}

/// What it wrote to standard output, and to standard error.
fn text_of(o: &Output) -> (String, String) {
    (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

/// A folder of a test's own, removed at its end.
struct Folder(PathBuf);

impl Folder {
    fn new(test: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("tenspile-{test}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn at(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes a Llama of one block in `folder`, as Hugging Face has models: BF16 weights in rows of 256 values, and a
/// SentencePiece vocabulary of 32 pieces.
fn small_model(folder: &Path) {
    std::fs::create_dir_all(folder).unwrap();
    let config = r#"{"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 256,
        "intermediate_size": 256, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 4,
        "vocab_size": 32, "rms_norm_eps": 1e-5, "max_position_embeddings": 128, "rope_theta": 10000.0,
        "tie_word_embeddings": false}"#;
    std::fs::write(folder.join("config.json"), config).unwrap();
    // tokenizer.model, a protobuf message: each piece is its field 1, with a text (1), a score (2) and a kind (3: 2
    // unknown, 3 control, 1 normal).
    let mut vocabulary = Vec::new();
    for i in 0..32u8 {
        let piece_text = match i {
            0 => "<unk>".to_string(),
            1 => "<s>".to_string(),
            2 => "</s>".to_string(),
            _ => char::from(b'a' + i - 3).to_string(),
        };
        let mut piece = vec![0x0a, piece_text.len() as u8];
        piece.extend(piece_text.as_bytes());
        piece.push(0x15);
        piece.extend((-f32::from(i)).to_le_bytes());
        piece.extend([0x18, [2, 3, 3].get(i as usize).copied().unwrap_or(1)]);
        vocabulary.extend([0x0a, piece.len() as u8]);
        vocabulary.extend(piece);
    }
    std::fs::write(folder.join("tokenizer.model"), vocabulary).unwrap();
    let mut tensors = vec![
        ("model.embed_tokens".to_string(), vec![32, 256]),
        ("lm_head".to_string(), vec![32, 256]),
        ("model.norm".to_string(), vec![256]),
    ];
    let block = |part: &str| format!("model.layers.0.{part}");
    tensors.extend(["input_layernorm", "post_attention_layernorm"].map(|n| (block(n), vec![256])));
    tensors
        .extend(["q_proj", "k_proj", "v_proj", "o_proj"].map(|n| (block(&format!("self_attn.{n}")), vec![256, 256])));
    tensors.extend(["gate_proj", "down_proj", "up_proj"].map(|n| (block(&format!("mlp.{n}")), vec![256, 256])));
    let (mut header, mut data) = (Vec::new(), Vec::new());
    let mut state = 1u32;
    for (name, shape) in tensors {
        let start = data.len();
        for _ in 0..shape.iter().product::<usize>() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let value = (state >> 8) as f32 / (1 << 24) as f32 - 0.5;
            data.extend(((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        header.push(format!(
            r#""{name}.weight":{{"dtype":"BF16","shape":{shape:?},"data_offsets":[{start},{}]}}"#,
            data.len()
        ));
    }
    let header = format!("{{{}}}", header.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.into_bytes());
    file.extend(data);
    std::fs::write(folder.join("model.safetensors"), file).unwrap();
}

#[test]
fn a_recipe_makes_the_file_its_plan_says() {
    let folder = Folder::new("make");
    let (model, recipe, out) = (folder.at("model"), folder.at("mix.recipe"), folder.at("mix.gguf"));
    small_model(Path::new(&model));
    std::fs::write(&recipe, "# a mix\ndefault = Q6_K\ntoken_embd = Q8_0\nattn_v @ 0 = Q5_K\n").unwrap();

    let planned = tenspile(&["plan", &recipe, &model]);
    let (said, complaints) = text_of(&planned);
    assert!(planned.status.success(), "{complaints}");
    assert!(said.starts_with("12 tensors"), "{said}");
    for format in ["Q6_K", "Q8_0", "Q5_K"] {
        assert!(said.contains(format), "{format}: {said}");
    }

    let made = tenspile(&["make", &recipe, &model, &out, "--meta", "general.name=A small mix"]);
    let (said, complaints) = text_of(&made);
    assert!(made.status.success(), "{complaints}");
    assert_eq!(complaints, "", "nothing on standard error where it is no terminal");
    assert!(said.contains("12 tensors") && said.contains("Q8_0 1") && said.contains("Q5_K 1"), "{said}");
    let file = std::fs::read(&out).unwrap();
    assert!(file.starts_with(b"GGUF"));
    assert!(file.windows(11).any(|w| w == b"A small mix"), "the name given is in the header");
    assert!(!Path::new(&format!("{out}.partial")).exists());
}

#[test]
fn a_line_that_names_nothing_is_said() {
    let folder = Folder::new("idle");
    let (model, recipe) = (folder.at("model"), folder.at("mix.recipe"));
    small_model(Path::new(&model));
    // A name no tensor has, a block the model has not, and rules that are used (one of them never first to match).
    let text =
        "default = Q6_K\nattn_vv = Q5_K\nffn_up @ 0,7 = Q5_K\nffn_down @ 7 = Q5_K # no such block\nffn_up = Q8_0\n";
    std::fs::write(&recipe, text).unwrap();
    let planned = tenspile(&["plan", &recipe, &model]);
    let (_, complaints) = text_of(&planned);
    assert!(planned.status.success(), "{complaints}");
    let said: Vec<&str> = complaints.lines().filter_map(|l| l.split("recipe: ").nth(1)).collect();
    assert_eq!(said, ["attn_vv = Q5_K", "ffn_down @ 7 = Q5_K"], "{complaints}");
}

#[test]
fn what_cannot_be_made_is_refused_and_leaves_nothing() {
    let folder = Folder::new("refused");
    let (model, out) = (folder.at("model"), folder.at("out.gguf"));
    small_model(Path::new(&model));
    // A format that needs an importance matrix, with none given; a recipe that is not there; a model that is not.
    for (arguments, reason) in [
        (["make", "IQ2_XXS", &model, &out], "matrix"),
        (["make", "no-such.recipe", &model, &out], "no-such.recipe"),
        (["make", "Q6_K", "no-such-folder", &out], "neither a model folder"),
    ] {
        let refused = tenspile(&arguments);
        let (_, complaints) = text_of(&refused);
        assert!(!refused.status.success(), "{arguments:?}");
        assert!(complaints.contains(reason), "{arguments:?}: {complaints}");
        assert!(!Path::new(&out).exists(), "{arguments:?}");
    }
}
