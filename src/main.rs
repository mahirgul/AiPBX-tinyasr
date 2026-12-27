#![forbid(unsafe_code)]

mod audio;
mod base64;
mod json;
mod worker;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::worker::{WorkerConfig, load_model_bundle, outcome_json, run_worker, transcribe_samples};

fn usage() {
    eprintln!(
        "aipbx-tinyasr {}\n\n\
         USAGE:\n\
         \taipbx-tinyasr version\n\
         \taipbx-tinyasr worker --vad <silero_vad.onnx> [--para <tinypar.tpar>] [--lid <tinylid.bin>] [--threads N]\n\
         \taipbx-tinyasr transcribe --model <model.tzf> --vad <silero_vad.onnx> [--para <tinypar.tpar>] [--lang <code>] [--beam 4] [--threads N] [--phrases a,b] <audio.wav>",
        env!("CARGO_PKG_VERSION")
    );
}

fn default_threads() -> usize {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    cpus.clamp(1, 4)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(|s| s.as_str()) else {
        usage();
        return ExitCode::from(2);
    };

    match cmd {
        "version" | "--version" | "-V" => {
            println!("aipbx-tinyasr {} (tinyasr v{})", env!("CARGO_PKG_VERSION"), tinyasr::version());
            ExitCode::SUCCESS
        }
        "help" | "--help" | "-h" => {
            usage();
            ExitCode::SUCCESS
        }
        "worker" => match parse_worker_args(&args[1..]).and_then(run_worker) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("aipbx-tinyasr worker error: {e}");
                ExitCode::FAILURE
            }
        },
        "transcribe" => match run_cli_transcribe(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("aipbx-tinyasr transcribe error: {e}");
                ExitCode::FAILURE
            }
        },
        _ => {
            usage();
            ExitCode::from(2)
        }
    }
}

fn parse_worker_args(args: &[String]) -> Result<WorkerConfig, String> {
    let mut vad_path: Option<PathBuf> = None;
    let mut para_path: Option<PathBuf> = None;
    let mut lid_path: Option<PathBuf> = None;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vad" => {
                i += 1;
                vad_path = Some(PathBuf::from(args.get(i).ok_or("--vad requires a value")?));
            }
            "--para" => {
                i += 1;
                para_path = Some(PathBuf::from(args.get(i).ok_or("--para requires a value")?));
            }
            "--lid" => {
                i += 1;
                lid_path = Some(PathBuf::from(args.get(i).ok_or("--lid requires a value")?));
            }
            "--threads" => {
                i += 1;
                let raw = args.get(i).ok_or("--threads requires a value")?;
                threads = raw
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads value")?
                    .clamp(1, 16);
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    Ok(WorkerConfig {
        vad_path: vad_path.ok_or("--vad is required")?,
        para_path,
        lid_path,
        threads,
    })
}

fn run_cli_transcribe(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut vad_path: Option<PathBuf> = None;
    let mut para_path: Option<PathBuf> = None;
    let mut lang = String::new();
    let mut beam = tinyasr::DEFAULT_BEAM;
    let mut threads = default_threads();
    let mut phrases: Vec<String> = Vec::new();
    let mut wav_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = Some(PathBuf::from(args.get(i).ok_or("--model requires a value")?));
            }
            "--vad" => {
                i += 1;
                vad_path = Some(PathBuf::from(args.get(i).ok_or("--vad requires a value")?));
            }
            "--para" => {
                i += 1;
                para_path = Some(PathBuf::from(args.get(i).ok_or("--para requires a value")?));
            }
            "--lang" => {
                i += 1;
                lang = args.get(i).ok_or("--lang requires a value")?.clone();
            }
            "--beam" => {
                i += 1;
                beam = args
                    .get(i)
                    .ok_or("--beam requires a value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --beam")?
                    .clamp(1, 8);
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads requires a value")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads")?
                    .clamp(1, 16);
            }
            "--phrases" => {
                i += 1;
                let raw = args.get(i).ok_or("--phrases requires a value")?;
                phrases.extend(
                    raw.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty()),
                );
            }
            other if other.starts_with("--") => return Err(format!("unknown option: {other}")),
            pos => {
                if wav_path.is_some() {
                    return Err("unexpected extra positional argument".into());
                }
                wav_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let model_path = model_path.ok_or("--model is required")?;
    let vad_path = vad_path.ok_or("--vad is required")?;
    let wav_path = wav_path.ok_or("<audio.wav> is required")?;

    let models = load_model_bundle(&model_path, &vad_path, para_path.as_deref(), threads)?;
    let decoded = audio::read_wav_file(&wav_path)?;
    let outcome = transcribe_samples(
        &models,
        &decoded.samples,
        decoded.duration_seconds,
        &lang,
        beam,
        &phrases,
        None,
    )?;
    println!("{}", outcome_json(&outcome).to_string());
    Ok(())
}
