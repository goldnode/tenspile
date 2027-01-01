//! # tenspile
//!
//! Makes GGUF model files from Hugging Face model directories by recipe: the checkpoint's tensors read, renamed and
//! reshaped as GGUF files hold them, each written in the number format the recipe gives it, with the tokenizer and the
//! model's settings as keys, in one pass.
//!
//! ```text
//!   tenspile plan RECIPE MODEL                             what the recipe gives the model, nothing written
//!   tenspile make RECIPE MODEL OUT.gguf [--imatrix FILE]     write the file
//! ```
//!
//! A *recipe* is a short text that says which number format each kind of tensor gets, block by block
//! (`tenslib::convert::Recipe`); a format's name alone stands for the recipe that gives it to every tensor.
//!
//! A *model* is a folder, or the name of a Hugging Face repository (`google/gemma-4-E2B-it`), which is downloaded into
//! Hugging Face's own cache the first time. The conversion and the download are tenslib's (its `convert` and `hub`
//! modules): this program reads the command line and the recipe, and reports.
//!
//! The model is always the checkpoint's own weights in F32, F16 or BF16: a checkpoint already quantised (FP8 or a
//! block format) is refused, so a file is never made by quantising values a second time. The only loss is the one the
//! recipe chooses.
//!
//! Not here: computing an importance matrix (`llama-imatrix` makes the files this reads), running a model.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use tenslib::canonical::{ArrayValue, TypedValue};
use tenslib::convert::imatrix::ImportanceMatrix;
use tenslib::convert::presets::requires_imatrix;
use tenslib::convert::{Choice, Recipe, Source, TypePlan};
use tenslib::dtype::DTypeId;
use tenslib::hub::{self, Environment, Hub, HubRef, Located, Progress};

/// Makes GGUF model files from Hugging Face models by recipe.
#[derive(Parser)]
#[command(name = "tenspile", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show what a recipe gives a model: each format's tensors and share of the bytes, and whether a matrix is needed.
    /// Nothing is written.
    Plan(PlanArgs),
    /// Make a GGUF file from a model by a recipe.
    ///
    /// The file is written to OUT.partial and renamed when complete, so an interrupted run leaves nothing that looks
    /// whole. A tensor whose format needs an importance matrix and has no entry in the one given is refused before
    /// anything is written.
    Make(MakeArgs),
}

#[derive(clap::Args)]
struct MakeArgs {
    /// The recipe file: which format each kind of tensor gets. Or a format's name (Q6_K), for all of them.
    recipe: PathBuf,
    /// The original model: its folder (config.json, the safetensors files and the tokenizer's files), or its name on
    /// Hugging Face (google/gemma-4-E2B-it, with @REVISION for one version of it), which is downloaded the first time.
    model: String,
    /// The GGUF file to write.
    output: PathBuf,
    /// An importance matrix (llama-imatrix's file, GGUF or .dat), for the formats that use one; IQ1_S, IQ1_M,
    /// IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS need it.
    #[arg(long)]
    imatrix: Option<PathBuf>,
    /// A descriptive key for the file's header, as KEY=VALUE: general.* keys only (general.name, general.license,
    /// general.license.link, general.size_label, general.base_model.0.name, ...). VALUE is text; `u32:N` gives a
    /// number (general.base_model.count=u32:1), `f32:X` one with decimals (general.sampling.temp=f32:0.7), and `list:A,B` a
    /// list of texts (general.tags=list:chat,vision).
    /// Repeatable.
    #[arg(long = "meta", value_name = "KEY=VALUE")]
    meta: Vec<String>,
}

#[derive(clap::Args)]
struct PlanArgs {
    /// The recipe file, or a format's name.
    recipe: PathBuf,
    /// The original model: its folder, or its name on Hugging Face, which is downloaded the first time.
    model: String,
}

fn main() -> ExitCode {
    let done = match Cli::parse().command {
        Command::Plan(a) => plan(&a),
        Command::Make(a) => make(&a),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tenspile: {e}");
            ExitCode::FAILURE
        }
    }
}

/// A message for the user.
type Failure = String;

/// Writes `text` to standard output. A reader that has closed it (`tenspile plan ... | head -1`) has what it wanted.
fn say(text: &str) {
    let _ = std::io::stdout().write_all(text.as_bytes());
}

/// The lines of the recipe at `path` that name none of the model's tensors `choices`: a part's name written wrong gives
/// no error, and its tensors get the default.
fn idle_rules(path: &Path, choices: &[Choice]) -> Vec<String> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let rules = text.lines().map(|l| l.split('#').next().unwrap_or("").trim());
    rules
        .filter(|rule| {
            let Some((part, _)) = rule.rsplit_once('=') else { return false };
            // The rule by itself, with a format of its own, against a default of another: whether it gives any tensor its.
            let alone = Recipe::parse(&format!("default = F32\n{part} = F16"));
            !matches!(part.trim(), "default" | "file_type")
                && alone.is_ok_and(|r| !choices.iter().any(|c| r.format_for(&c.name, &c.shape) == DTypeId::Float16))
        })
        .map(str::to_string)
        .collect()
}

/// Says which of a recipe's lines name none of the model's tensors, if any.
fn warn_of_idle_rules(path: &Path, choices: &[Choice]) {
    for rule in idle_rules(path, choices) {
        eprintln!("warning: no part of this model has the name and blocks of this line of the recipe: {rule}");
    }
}

/// The recipe at `path`; or, where there is no such file and `path` is a format's name, that format for every tensor.
fn read_recipe(path: &PathBuf) -> Result<Recipe, Failure> {
    if !path.exists()
        && let Some(format) = path.to_str().filter(|n| DTypeId::from_ggml_name(&n.to_uppercase()).is_some())
    {
        return Recipe::parse(&format!("default = {format}")).map_err(|e| e.to_string());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Recipe::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The folder of the model `name`: that folder, or the Hugging Face repository of that name, downloaded into the cache
/// if it is not there yet.
fn model_folder(name: &str) -> Result<PathBuf, Failure> {
    if Path::new(name).is_dir() {
        return Ok(PathBuf::from(name));
    }
    // A single file or one of several ready-made files names no original model.
    let repository = HubRef::parse(name).filter(|h| h.tag.is_none() && h.file.is_none() && !Path::new(name).exists());
    let Some(repository) = repository else {
        return Err(format!("{name} is neither a model folder nor a model's name on Hugging Face (organisation/name)"));
    };
    let ready_made =
        || format!("{name} holds GGUF files, already made: tenspile starts from the original model's repository");
    let env = Environment::from_process();
    match hub::locate(&repository, &env, true).map_err(|e| e.to_string())? {
        Located::Here(path) if path.is_dir() => Ok(path),
        Located::Here(_) => Err(ready_made()),
        // A plan that names a model file is for a repository of GGUF files: refused before anything is downloaded.
        Located::Fetch(plan) if !plan.model.is_empty() => Err(ready_made()),
        Located::Fetch(plan) => {
            eprintln!("Downloading {name}\n  into {}", hub::hub_cache(&env).0.display());
            let line = Line::new();
            Hub::with_user_agent(&env, concat!("tenspile/", env!("CARGO_PKG_VERSION")))
                .fetch(&plan, &mut |p| match p {
                    Progress::Receiving { file, done, total } => line.show(|| match total {
                        Some(t) => format!("{file}: {} of {} MiB", done >> 20, t >> 20),
                        None => format!("{file}: {} MiB", done >> 20),
                    }),
                    Progress::Checking { file, done, total } => {
                        line.show(|| format!("{file}: checking, {}%", 100 * done / total.max(1)));
                    }
                    Progress::Received { file } => line.keep(&format!("{file}: done")),
                    _ => {}
                })
                .map_err(|e| e.to_string())
        }
        _ => Err(format!("{name}: found in a way this tenspile does not know")),
    }
}

/// A line of progress on standard error, written over itself four times a second at most; at a terminal only, so that
/// a log holds none.
struct Line {
    /// When it was last written; `None` where it is not shown.
    shown: Option<RefCell<Instant>>,
}

impl Line {
    fn new() -> Line {
        Line { shown: std::io::stderr().is_terminal().then(|| RefCell::new(Instant::now())) }
    }

    /// Writes `text` over the line, unless it was written a moment ago.
    fn show(&self, text: impl FnOnce() -> String) {
        if let Some(shown) = &self.shown
            && shown.borrow().elapsed().as_millis() >= 250
        {
            *shown.borrow_mut() = Instant::now();
            eprint!("\r\x1b[K  {}", text());
            let _ = std::io::stderr().flush();
        }
    }

    /// Writes `text` over the line and leaves it there.
    fn keep(&self, text: &str) {
        self.clear();
        eprintln!("  {text}");
    }

    fn clear(&self) {
        if self.shown.is_some() {
            eprint!("\r\x1b[K");
        }
    }
}

fn make(a: &MakeArgs) -> Result<(), Failure> {
    let recipe = read_recipe(&a.recipe)?;
    let matrix = a
        .imatrix
        .as_deref()
        .map(|p| ImportanceMatrix::read(p).map_err(|e| format!("{}: {e}", p.display())))
        .transpose()?;
    let choose = |name: &str, shape: &[u64], _: DTypeId| recipe.format_for(name, shape);
    let plan = TypePlan::Each { choose: &choose, file_type: recipe.file_type() };
    let keys = a.meta.iter().map(|m| meta_key(m)).collect::<Result<Vec<_>, _>>()?;
    let folder = model_folder(&a.model)?;
    let started = Instant::now();
    let source = Source::open(&folder).map_err(|e| e.to_string())?;
    // How far it is: the values of the tensors begun, by the checkpoint's names, out of those of every weight matrix. A
    // mixture's experts are one tensor of the file, counted at the first of them.
    let mut sizes: HashMap<String, u64> = HashMap::new();
    let choices = source.choices().map_err(|e| e.to_string())?;
    warn_of_idle_rules(&a.recipe, &choices);
    for c in choices {
        *sizes.entry(c.origin.unwrap_or_default()).or_default() += c.shape.iter().product::<u64>();
    }
    let all = sizes.values().sum::<u64>().max(1);
    let (line, begun) = (Line::new(), RefCell::new(0));
    let follow = |name: &str| {
        line.show(|| format!("{}%  {name}", 100 * *begun.borrow() / all));
        *begun.borrow_mut() += sizes.get(name).copied().unwrap_or(0);
        Ok(None)
    };
    let matrix = matrix.as_ref().zip(a.imatrix.as_deref());
    let done = source.convert(&a.output, &plan, matrix, &keys, Some(&follow));
    line.clear();
    let done = done.map_err(|e| e.to_string())?;
    let formats: Vec<String> = done.formats.iter().map(|(n, c)| format!("{n} {c}")).collect();
    say(&format!(
        "{}: {} tensors ({}), {} bytes, {:.1} s\n",
        a.output.display(),
        done.tensors,
        formats.join(", "),
        done.bytes,
        started.elapsed().as_secs_f64()
    ));
    if done.corrected > 0 {
        say(&format!(
            "{} tensors written so that their errors cancel, by the importance matrix's directions\n",
            done.corrected
        ));
    }
    Ok(())
}

/// A `--meta KEY=VALUE` as the key and its value: text, a number for `u32:N` and `f32:X`, a list of texts for `list:A,B`.
fn meta_key(m: &str) -> Result<(String, TypedValue), Failure> {
    let (key, value) = m.split_once('=').ok_or_else(|| format!("--meta {m}: expected KEY=VALUE"))?;
    let value = if let Some(n) = value.strip_prefix("u32:") {
        TypedValue::U32(n.parse().map_err(|_| format!("--meta {m}: {n} is not a whole number"))?)
    } else if let Some(x) = value.strip_prefix("f32:") {
        let x: f32 =
            x.parse().ok().filter(|x: &f32| x.is_finite()).ok_or_else(|| format!("--meta {m}: {x} is not a number"))?;
        TypedValue::F32(x)
    } else if let Some(texts) = value.strip_prefix("list:") {
        TypedValue::Array(ArrayValue::String(texts.split(',').map(|t| t.trim().to_string()).collect()))
    } else {
        TypedValue::String(value.to_string())
    };
    Ok((key.to_string(), value))
}

fn plan(a: &PlanArgs) -> Result<(), Failure> {
    let recipe = read_recipe(&a.recipe)?;
    let folder = model_folder(&a.model)?;
    let choose = |name: &str, shape: &[u64], _: DTypeId| recipe.format_for(name, shape);
    let plan = TypePlan::Each { choose: &choose, file_type: recipe.file_type() };
    let source = Source::open(&folder).map_err(|e| e.to_string())?;
    warn_of_idle_rules(&a.recipe, &source.choices().map_err(|e| e.to_string())?);
    let planned = source.plan(&plan).map_err(|e| e.to_string())?;
    // Each format's tensors and bytes, and the tensors whose format needs an importance matrix.
    let mut counts: Vec<(&str, usize, u64)> = Vec::new();
    let mut need_matrix = 0;
    for (name, shape, dtype) in &planned.tensors {
        let values: u64 = shape.iter().product();
        let bytes = dtype.bytes_for(values as usize).unwrap_or(0) as u64;
        let format = dtype.ggml_type().map_or("?", |g| g.name);
        let weighted_only = !tenslib::quant::can_quantize(*dtype) && tenslib::quant::can_quantize_weighted(*dtype);
        if requires_imatrix(name, format, recipe.file_type()) || weighted_only {
            need_matrix += 1;
        }
        match counts.iter_mut().find(|(n, _, _)| *n == format) {
            Some((_, c, b)) => (*c, *b) = (*c + 1, *b + bytes),
            None => counts.push((format, 1, bytes)),
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.2));
    let total: u64 = counts.iter().map(|(_, _, b)| b).sum();
    let mut said =
        format!("{} tensors, {} bytes of tensor data ({:.2} GB)\n", planned.tensors.len(), total, total as f64 / 1e9);
    for (format, count, bytes) in &counts {
        let share = 100.0 * *bytes as f64 / total.max(1) as f64;
        said += &format!("  {format:<8} {count:>5} tensors {share:>6.1}%\n");
    }
    if need_matrix > 0 {
        said += &format!("{need_matrix} tensors need an importance matrix (--imatrix) for their formats\n");
    }
    say(&said);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn the_command_line_is_well_formed() {
        Cli::command().debug_assert();
    }

    /// man/ holds the manual pages the Linux packages install (`man tenspile`, `man tenspile-make`), made from the text of `--help`;
    /// `TENSPILE_WRITE_MAN=1 cargo test manual_pages` writes them. Without the version, so that they change only when the help
    /// does.
    #[test]
    fn the_manual_pages_are_those_of_the_command_line() {
        fn page(command: &clap::Command, name: &str, pages: &mut Vec<(String, Vec<u8>)>) {
            let titled = command.clone().name(&*name.to_string().leak()).bin_name(name.replace('-', " "));
            let man = |c: clap::Command| clap_mangen::Man::new(c).source("tenspile").manual("tenspile manual");
            let mut text = Vec::new();
            man(titled.clone()).render_title(&mut text).unwrap();
            man(titled.clone()).render_name_section(&mut text).unwrap();
            // Below, a text whose second paragraph says its first again, and more, begins with the second.
            let once = |text: String| match text.split_once("\n\n") {
                Some((first, rest)) if first.split([' ', ':']).take(2).eq(rest.split([' ', ':']).take(2)) => {
                    rest.to_string()
                }
                _ => text,
            };
            let titled = match titled.get_long_about().map(|t| once(t.to_string())) {
                Some(text) => titled.about(text).long_about(None::<&str>),
                None => titled,
            };
            let man = man(titled.mut_args(|a| match a.get_long_help().map(|t| once(t.to_string())) {
                Some(text) => a.help(text).long_help(None::<&str>),
                None => a,
            }));
            man.render_synopsis_section(&mut text).unwrap();
            man.render_description_section(&mut text).unwrap();
            man.render_options_section(&mut text).unwrap();
            if command.get_subcommands().any(|s| !s.is_hide_set()) {
                man.render_subcommands_section(&mut text).unwrap();
            }
            text.extend(b".SH \"SEE ALSO\"\nThe guide, with examples: https://github.com/goldnode/tenspile\n");
            pages.push((format!("{name}.1"), text));
            for sub in command.get_subcommands().filter(|s| !s.is_hide_set() && s.get_name() != "help") {
                page(sub, &format!("{name}-{}", sub.get_name()), pages);
            }
        }
        let mut command = Cli::command();
        command.build();
        let mut pages = Vec::new();
        page(&command, "tenspile", &mut pages);
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("man");
        if std::env::var_os("TENSPILE_WRITE_MAN").is_some() {
            std::fs::create_dir_all(&folder).unwrap();
            for (name, text) in &pages {
                std::fs::write(folder.join(name), text).unwrap();
            }
        }
        let mut there: Vec<String> =
            std::fs::read_dir(&folder).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        let mut wanted: Vec<String> = pages.iter().map(|(name, _)| name.clone()).collect();
        there.sort();
        wanted.sort();
        assert_eq!(there, wanted, "man/ holds a page for each command, and no other");
        for (name, text) in &pages {
            // A checkout on Windows may have other line ends.
            let found = std::fs::read_to_string(folder.join(name)).unwrap().replace("\r\n", "\n");
            assert!(
                found.as_bytes() == text,
                "man/{name} is not what the command line says: run TENSPILE_WRITE_MAN=1 cargo test manual_pages, and \
                 commit man/"
            );
        }
    }

    #[test]
    fn details_are_texts_numbers_and_lists() {
        assert_eq!(meta_key("general.name=A = B").unwrap().1, TypedValue::String("A = B".into()));
        assert_eq!(meta_key("general.base_model.count=u32:1").unwrap().1, TypedValue::U32(1));
        let tags = TypedValue::Array(ArrayValue::String(vec!["chat".into(), "vision".into()]));
        assert_eq!(meta_key("general.tags=list:chat, vision").unwrap().1, tags);
        assert_eq!(meta_key("general.sampling.temp=f32:0.7").unwrap().1, TypedValue::F32(0.7));
        assert!(
            meta_key("general.sampling.temp=f32:warm").is_err() && meta_key("general.sampling.temp=f32:inf").is_err()
        );
        assert!(meta_key("general.name").is_err() && meta_key("general.base_model.count=u32:one").is_err());
    }

    #[test]
    fn a_formats_name_is_a_recipe() {
        let recipe = read_recipe(&PathBuf::from("q6_k")).unwrap();
        assert_eq!(recipe, Recipe::parse("default = Q6_K").unwrap());
        // Neither a file nor a format.
        assert!(read_recipe(&PathBuf::from("Q9_Z")).unwrap_err().contains("Q9_Z"));
    }

    #[test]
    fn a_model_is_a_folder_or_a_repository() {
        let here = env!("CARGO_MANIFEST_DIR");
        assert_eq!(model_folder(here).unwrap(), PathBuf::from(here));
        // A file, a name with no organisation, one file of a repository, and one of its ready-made files.
        for name in ["Cargo.toml", "no-such-folder", "org/name:weights.safetensors", "org/name:Q4_K_M"] {
            assert!(model_folder(name).unwrap_err().contains("neither a model folder"), "{name}");
        }
    }

    #[test]
    fn a_recipe_comes_first() {
        assert!(Cli::try_parse_from(["tenspile", "make", "mix.recipe", "model/", "out.gguf"]).is_ok());
        assert!(
            Cli::try_parse_from(["tenspile", "make", "mix.recipe", "model/", "out.gguf", "--imatrix", "m"]).is_ok()
        );
        assert!(Cli::try_parse_from(["tenspile", "make", "model/", "out.gguf"]).is_err());
        assert!(Cli::try_parse_from(["tenspile", "plan", "mix.recipe", "model/"]).is_ok());
    }
}
