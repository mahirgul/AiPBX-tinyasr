//! Persistent stdin/stdout NDJSON worker and shared transcription helpers.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::audio::{self, MAX_WAV_BYTES};
use crate::base64;
use crate::json::{self, Json};

const MAX_LOADED_MODELS: usize = 8;
const MAX_LINE_BYTES: usize = 36 * 1024 * 1024;
const LINE_BUF_BASE_CAP: usize = 4096;
const MAX_PHRASES: usize = 32;
const MAX_PHRASE_LEN: usize = 64;

pub struct WorkerConfig {
    pub vad_path: PathBuf,
    pub para_path: Option<PathBuf>,
    pub lid_path: Option<PathBuf>,
    pub threads: usize,
}

pub struct TranscribeOutcome {
    pub text: String,
    pub language: String,
    pub audio_seconds: f64,
    pub elapsed_ms: u64,
    pub realtime_factor: f64,
    pub words_count: usize,
}

pub fn rss_mb() -> f64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(kb) = tok.parse::<u64>() {
                        return ((kb as f64) / 1024.0 * 10.0).round() / 10.0;
                    }
                }
            }
        }
    }
    0.0
}

pub fn resolve_language(
    models: &tinyasr::Models,
    requested: &str,
    samples: &[f32],
    lid: Option<&mut tinyasr::lid::Model>,
) -> Result<String, String> {
    let available = models.langs();
    if available.is_empty() {
        return Err("model declares no languages".into());
    }
    let req = requested.trim();
    if !req.is_empty() && !req.eq_ignore_ascii_case("auto") {
        // 1. Exact match (case-insensitive, '-' == '_')
        let norm = |s: &str| s.to_ascii_lowercase().replace('_', "-");
        let req_norm = norm(req);
        if let Some(&c) = available.iter().find(|c| norm(c) == req_norm) {
            return Ok(c.to_string());
        }
        // 2. Primary language subtag match (e.g. "tr-TR" -> "tr", "de-DE" -> "de")
        let req_base = req_norm.split('-').next().unwrap_or("");
        if !req_base.is_empty() {
            if let Some(&c) = available
                .iter()
                .find(|c| norm(c).split('-').next().unwrap_or("") == req_base)
            {
                return Ok(c.to_string());
            }
        }
    }
    // 3. Auto-detect via tinylid when available and the bundle has multiple languages.
    if available.len() > 1 {
        if let Some(lid_model) = lid {
            if let Some((detected, _prob)) = lid_model.detect(samples, &available) {
                return Ok(detected);
            }
        }
    }
    // 4. Default to the model's primary language.
    Ok(available[0].to_string())
}

pub fn transcribe_samples(
    models: &tinyasr::Models,
    samples: &[f32],
    audio_seconds: f64,
    requested_lang: &str,
    beam: usize,
    phrases: &[String],
    lid: Option<&mut tinyasr::lid::Model>,
) -> Result<TranscribeOutcome, String> {
    let lang = resolve_language(models, requested_lang, samples, lid)?;
    let beam = beam.clamp(1, 8);
    let t0 = Instant::now();
    let mut tr = tinyasr::Transcription::new(models, &lang, beam)?;

    let clean_phrases: Vec<String> = phrases
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && s.len() <= MAX_PHRASE_LEN)
        .take(MAX_PHRASES)
        .map(|s| s.to_string())
        .collect();
    if !clean_phrases.is_empty() {
        let refs: Vec<&str> = clean_phrases.iter().map(|s| s.as_str()).collect();
        tr.set_context_phrases(&refs, tinyasr::DEFAULT_CONTEXT_SCORE);
    }

    tr.push(samples);
    tr.finish();

    let mut text = String::new();
    let mut words_count = 0usize;
    for piece in tr {
        for w in piece {
            if !text.is_empty() && !w.join && !text.ends_with('\n') && !w.text.starts_with('\n') {
                text.push(' ');
            }
            text.push_str(&w.text);
            if !w.text.trim().is_empty() {
                words_count += 1;
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let elapsed_ms = (elapsed * 1000.0).round() as u64;
    let realtime_factor = if elapsed > 0.0 && audio_seconds > 0.0 {
        ((audio_seconds / elapsed) * 100.0).round() / 100.0
    } else {
        0.0
    };

    Ok(TranscribeOutcome {
        text: text.trim().to_string(),
        language: lang,
        audio_seconds: (audio_seconds * 1000.0).round() / 1000.0,
        elapsed_ms,
        realtime_factor,
        words_count,
    })
}

pub fn load_model_bundle(
    asr_path: &Path,
    vad_path: &Path,
    para_path: Option<&Path>,
    threads: usize,
) -> Result<tinyasr::Models, String> {
    let mut models = tinyasr::Models::load_file(asr_path, vad_path)
        .map_err(|e| format!("failed to load model: {e}"))?;
    if let Some(p) = para_path {
        if p.is_file() {
            models
                .set_para_file(Some(p))
                .map_err(|e| format!("failed to load tinypar: {e}"))?;
        }
    }
    models.set_threads(threads.max(1));
    Ok(models)
}

pub fn outcome_json(out: &TranscribeOutcome) -> Json {
    json::obj(vec![
        ("ok", Json::Bool(true)),
        ("text", Json::Str(out.text.clone())),
        ("language", Json::Str(out.language.clone())),
        ("audio_seconds", Json::Number(out.audio_seconds)),
        ("elapsed_ms", Json::Number(out.elapsed_ms as f64)),
        ("realtime_factor", Json::Number(out.realtime_factor)),
        ("words_count", Json::Number(out.words_count as f64)),
    ])
}

fn err_json(msg: impl Into<String>) -> Json {
    json::obj(vec![
        ("ok", Json::Bool(false)),
        ("error", Json::Str(msg.into())),
    ])
}

fn valid_model_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.'))
}

fn reset_line_buf(buf: &mut Vec<u8>) {
    buf.clear();
    if buf.capacity() > LINE_BUF_BASE_CAP {
        buf.shrink_to(LINE_BUF_BASE_CAP);
    }
}

pub fn run_worker(cfg: WorkerConfig) -> Result<(), String> {
    if !cfg.vad_path.is_file() {
        return Err(format!("VAD file not found: {}", cfg.vad_path.display()));
    }
    let mut lid_model = if let Some(ref lp) = cfg.lid_path {
        if lp.is_file() {
            let bytes = std::fs::read(lp).map_err(|e| format!("cannot read tinylid: {e}"))?;
            let vad_bytes = std::fs::read(&cfg.vad_path).map_err(|e| format!("cannot read vad: {e}"))?;
            let mut m = tinyasr::lid::Model::from_bytes(&bytes)
                .map_err(|e| format!("cannot load tinylid: {e}"))?;
            m.set_vad(&vad_bytes)
                .map_err(|e| format!("cannot attach vad to tinylid: {e}"))?;
            Some(m)
        } else {
            None
        }
    } else {
        None
    };

    let mut loaded: HashMap<String, tinyasr::Models> = HashMap::new();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    let mut line_buf = Vec::with_capacity(LINE_BUF_BASE_CAP);

    loop {
        reset_line_buf(&mut line_buf);
        let mut total = 0usize;
        let mut eof = false;
        let mut too_long = false;
        loop {
            let avail = reader.fill_buf().map_err(|e| format!("stdin read error: {e}"))?;
            if avail.is_empty() {
                eof = true;
                break;
            }
            if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
                let take = nl + 1;
                if total + take <= MAX_LINE_BYTES {
                    line_buf.extend_from_slice(&avail[..nl]);
                } else {
                    too_long = true;
                }
                reader.consume(take);
                break;
            }
            let len = avail.len();
            if total + len <= MAX_LINE_BYTES {
                line_buf.extend_from_slice(avail);
            } else {
                too_long = true;
            }
            total += len;
            reader.consume(len);
        }

        if eof && line_buf.is_empty() {
            break;
        }
        if too_long {
            writeln!(writer, "{}", err_json("request line exceeds limit").to_string())
                .map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())?;
            continue;
        }
        if line_buf.last() == Some(&b'\r') {
            line_buf.pop();
        }
        if line_buf.is_empty() {
            continue;
        }

        let parsed = std::str::from_utf8(&line_buf)
            .map_err(|_| "invalid utf-8 request".to_string())
            .and_then(json::parse);
        reset_line_buf(&mut line_buf);
        let resp = match parsed {
            Err(e) => err_json(e),
            Ok(req) => {
                let cmd = req.get_str("cmd").unwrap_or("");
                if cmd == "shutdown" {
                    let _ = writeln!(writer, "{}", json::obj(vec![("ok", Json::Bool(true))]).to_string());
                    let _ = writer.flush();
                    break;
                }
                handle_command(cmd, &req, &cfg, &mut loaded, lid_model.as_mut())
            }
        };

        writeln!(writer, "{}", resp.to_string()).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}

fn handle_command(
    cmd: &str,
    req: &Json,
    cfg: &WorkerConfig,
    loaded: &mut HashMap<String, tinyasr::Models>,
    lid: Option<&mut tinyasr::lid::Model>,
) -> Json {
    match cmd {
        "health" => {
            let mut ids: Vec<String> = loaded.keys().cloned().collect();
            ids.sort();
            json::obj(vec![
                ("ok", Json::Bool(true)),
                ("version", Json::Str(env!("CARGO_PKG_VERSION").to_string())),
                ("tinyasr_version", Json::Number(tinyasr::version() as f64)),
                ("threads", Json::Number(cfg.threads as f64)),
                ("models", Json::Array(ids.into_iter().map(Json::Str).collect())),
                ("rss_mb", Json::Number(rss_mb())),
            ])
        }
        "load" => {
            let model_id = match req.get_str("model") {
                Some(id) if valid_model_id(id) => id.to_string(),
                _ => return err_json("invalid model id"),
            };
            let path_str = match req.get_str("path") {
                Some(p) if !p.is_empty() && !p.contains('\0') => p,
                _ => return err_json("invalid model path"),
            };
            if !loaded.contains_key(&model_id) && loaded.len() >= MAX_LOADED_MODELS {
                return err_json(format!("maximum {MAX_LOADED_MODELS} models already loaded"));
            }
            let t0 = Instant::now();
            match load_model_bundle(
                Path::new(path_str),
                &cfg.vad_path,
                cfg.para_path.as_deref(),
                cfg.threads,
            ) {
                Ok(m) => {
                    let langs: Vec<Json> = m.langs().into_iter().map(|s| Json::Str(s.to_string())).collect();
                    let load_ms = t0.elapsed().as_millis() as f64;
                    loaded.insert(model_id.clone(), m);
                    json::obj(vec![
                        ("ok", Json::Bool(true)),
                        ("model", Json::Str(model_id)),
                        ("langs", Json::Array(langs)),
                        ("load_ms", Json::Number(load_ms)),
                        ("rss_mb", Json::Number(rss_mb())),
                    ])
                }
                Err(e) => err_json(e),
            }
        }
        "unload" => {
            let model_id = match req.get_str("model") {
                Some(id) if valid_model_id(id) => id,
                _ => return err_json("invalid model id"),
            };
            loaded.remove(model_id);
            json::obj(vec![
                ("ok", Json::Bool(true)),
                ("model", Json::Str(model_id.to_string())),
                ("rss_mb", Json::Number(rss_mb())),
            ])
        }
        "transcribe" => {
            let model_id = match req.get_str("model") {
                Some(id) if valid_model_id(id) => id,
                _ => return err_json("invalid model id"),
            };
            let Some(models) = loaded.get(model_id) else {
                return err_json("model not loaded");
            };
            let decoded = if let Some(b64) = req.get_str("wav_b64") {
                match base64::decode(b64, MAX_WAV_BYTES).and_then(|bytes| audio::decode_wav_bytes(&bytes)) {
                    Ok(a) => a,
                    Err(e) => return err_json(e),
                }
            } else if let Some(wp) = req.get_str("wav_path") {
                if wp.contains('\0') {
                    return err_json("invalid wav_path");
                }
                match audio::read_wav_file(Path::new(wp)) {
                    Ok(a) => a,
                    Err(e) => return err_json(e),
                }
            } else {
                return err_json("wav_b64 or wav_path is required");
            };

            let lang = req.get_str("lang").unwrap_or("");
            let beam = req.get_u64("beam").unwrap_or(tinyasr::DEFAULT_BEAM as u64) as usize;
            let phrases = req.get_str_list("phrases");

            match transcribe_samples(
                models,
                &decoded.samples,
                decoded.duration_seconds,
                lang,
                beam,
                &phrases,
                lid,
            ) {
                Ok(out) => outcome_json(&out),
                Err(e) => err_json(e),
            }
        }
        _ => err_json("unknown command"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_line_buf_shrinks_oversized_capacity() {
        let mut buf = Vec::with_capacity(LINE_BUF_BASE_CAP);
        buf.extend_from_slice(&vec![b'x'; 128 * 1024]);
        assert!(buf.capacity() >= 128 * 1024);

        reset_line_buf(&mut buf);
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), LINE_BUF_BASE_CAP);
    }
}
