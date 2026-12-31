//! Hardened WAV parser and 16 kHz mono float32 resampler (no unsafe, zero external crates).

use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
pub const MAX_WAV_BYTES: usize = 26 * 1024 * 1024; // 26 MiB (> 24 MiB portal cap)
pub const MAX_OUT_SAMPLES: usize = 3600 * TARGET_SAMPLE_RATE as usize; // 1 hour max

const FMT_PCM: u16 = 1;
const FMT_IEEE_FLOAT: u16 = 3;
const FMT_ALAW: u16 = 6;
const FMT_MULAW: u16 = 7;
const FMT_EXTENSIBLE: u16 = 0xFFFE;

// Full 16-byte KSDATAFORMAT_SUBTYPE_* GUIDs for WAVEFORMATEXTENSIBLE:
// {00000001-0000-0010-8000-00aa00389b71} (PCM) and {00000003-0000-0010-8000-00aa00389b71} (IEEE_FLOAT).
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

#[derive(Debug)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub orig_sample_rate: u32,
    pub duration_seconds: f64,
}

pub fn read_wav_file(path: &Path) -> Result<DecodedAudio, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat wav: {e}"))?;
    if !meta.is_file() {
        return Err("wav path is not a regular file".into());
    }
    if meta.len() as usize > MAX_WAV_BYTES {
        return Err(format!("wav file exceeds {} byte limit", MAX_WAV_BYTES));
    }
    let f = File::open(path).map_err(|e| format!("cannot open wav: {e}"))?;
    let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_WAV_BYTES));
    f.take((MAX_WAV_BYTES + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|e| format!("cannot read wav: {e}"))?;
    if buf.len() > MAX_WAV_BYTES {
        return Err(format!("wav file exceeds {} byte limit", MAX_WAV_BYTES));
    }
    decode_wav_bytes(&buf)
}

pub fn decode_wav_bytes(buf: &[u8]) -> Result<DecodedAudio, String> {
    if buf.len() > MAX_WAV_BYTES {
        return Err(format!("wav exceeds {} byte limit", MAX_WAV_BYTES));
    }
    if buf.len() < 44 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        return Err("invalid WAV header (expected RIFF/WAVE)".into());
    }

    let mut pos = 12usize;
    let mut fmt_seen = false;
    let mut audio_fmt = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= buf.len() {
        let id = &buf[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]) as usize;
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(chunk_size).min(buf.len());

        if id == b"fmt " {
            if data_end - data_start < 16 {
                return Err("truncated WAV fmt chunk".into());
            }
            let raw_fmt = u16::from_le_bytes([buf[data_start], buf[data_start + 1]]);
            channels = u16::from_le_bytes([buf[data_start + 2], buf[data_start + 3]]);
            sample_rate = u32::from_le_bytes([
                buf[data_start + 4],
                buf[data_start + 5],
                buf[data_start + 6],
                buf[data_start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([buf[data_start + 14], buf[data_start + 15]]);
            audio_fmt = if raw_fmt == FMT_EXTENSIBLE {
                if data_end - data_start < 40 {
                    return Err("truncated WAVEFORMATEXTENSIBLE fmt chunk".into());
                }
                let subformat = &buf[data_start + 24..data_start + 40];
                if subformat == KSDATAFORMAT_SUBTYPE_PCM {
                    FMT_PCM
                } else if subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                    FMT_IEEE_FLOAT
                } else {
                    return Err("unsupported WAVEFORMATEXTENSIBLE SubFormat GUID".into());
                }
            } else {
                raw_fmt
            };
            fmt_seen = true;
        } else if id == b"data" {
            data_slice = Some(&buf[data_start..data_end]);
            if fmt_seen {
                break;
            }
        }

        let padded = chunk_size.saturating_add(chunk_size & 1);
        let next_pos = data_start.saturating_add(padded);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    if !fmt_seen {
        return Err("missing WAV fmt chunk".into());
    }
    let data = data_slice.ok_or_else(|| "missing WAV data chunk".to_string())?;
    if channels == 0 || channels > 8 {
        return Err(format!("unsupported channel count: {channels}"));
    }
    if !(4000..=192_000).contains(&sample_rate) {
        return Err(format!("unsupported sample rate: {sample_rate}"));
    }

    let bytes_per_sample: usize = match (audio_fmt, bits_per_sample) {
        (FMT_PCM, 16) => 2,
        (FMT_PCM, 8) => 1,
        (FMT_IEEE_FLOAT, 32) => 4,
        (FMT_MULAW, 8) | (FMT_ALAW, 8) => 1,
        _ => {
            return Err(format!(
                "unsupported WAV format tag={audio_fmt} bits={bits_per_sample}"
            ));
        }
    };

    let frame_bytes = (channels as usize) * bytes_per_sample;
    let num_frames = data.len() / frame_bytes;
    let expected_out = ((num_frames as u64) * (TARGET_SAMPLE_RATE as u64))
        .div_ceil(sample_rate as u64) as usize;
    if expected_out > MAX_OUT_SAMPLES {
        return Err("audio duration exceeds 1 hour limit".into());
    }

    let mut mono = Vec::with_capacity(num_frames);
    let inv_ch = 1.0f32 / (channels as f32);
    for i in 0..num_frames {
        let base = i * frame_bytes;
        let mut acc = 0.0f32;
        for c in 0..channels as usize {
            let off = base + c * bytes_per_sample;
            let s = match (audio_fmt, bits_per_sample) {
                (FMT_PCM, 16) => {
                    let v = i16::from_le_bytes([data[off], data[off + 1]]);
                    (v as f32) / 32768.0
                }
                (FMT_PCM, 8) => ((data[off] as i32) - 128) as f32 / 128.0,
                (FMT_IEEE_FLOAT, 32) => {
                    let v = f32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
                }
                (FMT_MULAW, 8) => (decode_mulaw(data[off]) as f32) / 32768.0,
                (FMT_ALAW, 8) => (decode_alaw(data[off]) as f32) / 32768.0,
                _ => 0.0,
            };
            acc += s;
        }
        mono.push((acc * inv_ch).clamp(-1.0, 1.0));
    }

    let duration_seconds = (num_frames as f64) / (sample_rate as f64);
    let samples = if sample_rate == TARGET_SAMPLE_RATE || mono.is_empty() {
        mono
    } else {
        resample_to_16k(&mono, sample_rate)
    };

    Ok(DecodedAudio {
        samples,
        orig_sample_rate: sample_rate,
        duration_seconds,
    })
}

/// ITU-T G.711 μ-law byte to 16-bit linear PCM.
#[inline]
fn decode_mulaw(u: u8) -> i16 {
    let u = !u;
    let sign = u & 0x80;
    let exponent = ((u >> 4) & 0x07) as i32;
    let mantissa = (u & 0x0F) as i32;
    let sample = ((mantissa << 3) + 0x84) << exponent;
    let pcm = sample - 0x84;
    if sign != 0 { -pcm as i16 } else { pcm as i16 }
}

/// ITU-T G.711 A-law byte to 16-bit linear PCM.
#[inline]
fn decode_alaw(a: u8) -> i16 {
    let a = a ^ 0x55;
    let sign = a & 0x80;
    let exponent = ((a >> 4) & 0x07) as i32;
    let mut t = ((a & 0x0F) as i32) << 4;
    t = match exponent {
        0 => t + 8,
        1 => t + 0x108,
        _ => (t + 0x108) << (exponent - 1),
    };
    if sign != 0 { t as i16 } else { -(t as i16) }
}

/// Catmull-Rom cubic interpolation resampler (with simple box-prefilter when downsampling > 1.5x).
fn resample_to_16k(input: &[f32], src_rate: u32) -> Vec<f32> {
    if input.len() < 4 {
        let out_len = ((input.len() as u64) * (TARGET_SAMPLE_RATE as u64) / (src_rate as u64)) as usize;
        let mut out = Vec::with_capacity(out_len);
        let ratio = (src_rate as f64) / (TARGET_SAMPLE_RATE as f64);
        for i in 0..out_len {
            let idx = ((i as f64) * ratio) as usize;
            out.push(input[idx.min(input.len() - 1)]);
        }
        return out;
    }

    // For downsampling (e.g. 48 kHz -> 16 kHz, 24 kHz -> 16 kHz), average local window to curb aliasing.
    let src_len = input.len();
    let out_len = ((src_len as u64) * (TARGET_SAMPLE_RATE as u64) / (src_rate as u64)) as usize;
    let mut out = Vec::with_capacity(out_len);
    let ratio = (src_rate as f64) / (TARGET_SAMPLE_RATE as f64);

    if src_rate > TARGET_SAMPLE_RATE && ratio >= 1.5 {
        let half = (ratio * 0.5).ceil() as isize;
        for i in 0..out_len {
            let center = (i as f64) * ratio;
            let c_idx = center.round() as isize;
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            for k in -half..=half {
                let idx = (c_idx + k).clamp(0, (src_len - 1) as isize) as usize;
                let dist = ((idx as f64) - center) / ratio;
                if dist.abs() < 1.0 {
                    // Hann-like triangular/raised-cosine weight
                    let w = 0.5 * (1.0 + (std::f64::consts::PI * dist).cos());
                    sum += (input[idx] as f64) * w;
                    wsum += w;
                }
            }
            let val = if wsum > 0.0 { (sum / wsum) as f32 } else { 0.0 };
            out.push(val.clamp(-1.0, 1.0));
        }
        return out;
    }

    // Upsampling (e.g. 8 kHz -> 16 kHz): Catmull-Rom cubic interpolation.
    let max_i = (src_len - 1) as isize;
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as isize;
        let t = (pos - (idx as f64)) as f32;
        let p0 = input[(idx - 1).clamp(0, max_i) as usize];
        let p1 = input[idx.clamp(0, max_i) as usize];
        let p2 = input[(idx + 1).clamp(0, max_i) as usize];
        let p3 = input[(idx + 2).clamp(0, max_i) as usize];
        let t2 = t * t;
        let t3 = t2 * t;
        let v = 0.5
            * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
        out.push(v.clamp(-1.0, 1.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav(fmt: u16, ch: u16, sr: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let block_align = ch * (bits / 8);
        let byte_rate = sr * (block_align as u32);
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&fmt.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn decodes_8khz_pcm16_and_upsamples() {
        let mut pcm = Vec::new();
        for i in 0..800 {
            let s = (16000.0 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 8000.0).sin()) as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let wav = make_wav(FMT_PCM, 1, 8000, 16, &pcm);
        let dec = decode_wav_bytes(&wav).unwrap();
        assert_eq!(dec.orig_sample_rate, 8000);
        assert_eq!(dec.samples.len(), 1600);
        assert!((dec.duration_seconds - 0.1).abs() < 1e-6);
    }

    #[test]
    fn decodes_48khz_stereo_and_downsamples() {
        let mut pcm = Vec::new();
        for _ in 0..4800 {
            let s: i16 = 8192;
            pcm.extend_from_slice(&s.to_le_bytes());
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let wav = make_wav(FMT_PCM, 2, 48000, 16, &pcm);
        let dec = decode_wav_bytes(&wav).unwrap();
        assert_eq!(dec.samples.len(), 1600);
        assert!((dec.samples[800] - 0.25).abs() < 0.02);
    }

    #[test]
    fn decodes_mulaw_and_alaw() {
        let wav_u = make_wav(FMT_MULAW, 1, 8000, 8, &[0xFF; 80]);
        let dec_u = decode_wav_bytes(&wav_u).unwrap();
        assert_eq!(dec_u.samples.len(), 160);
        assert!(dec_u.samples.iter().all(|s| s.abs() < 0.01));

        let wav_a = make_wav(FMT_ALAW, 1, 8000, 8, &[0xD5; 80]);
        let dec_a = decode_wav_bytes(&wav_a).unwrap();
        assert_eq!(dec_a.samples.len(), 160);
        assert!(dec_a.samples.iter().all(|s| s.abs() < 0.01));
    }

    #[test]
    fn rejects_invalid_wav() {
        assert!(decode_wav_bytes(b"not a wav").is_err());
        assert!(decode_wav_bytes(&make_wav(FMT_PCM, 0, 8000, 16, &[])).is_err());
        assert!(decode_wav_bytes(&make_wav(FMT_PCM, 1, 100, 16, &[])).is_err());
    }

    fn make_extensible_wav(subformat: &[u8; 16], ch: u16, sr: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let block_align = ch * (bits / 8);
        let byte_rate = sr * (block_align as u32);
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(60 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&FMT_EXTENSIBLE.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        out.extend_from_slice(&bits.to_le_bytes()); // wValidBitsPerSample
        out.extend_from_slice(&0u32.to_le_bytes()); // dwChannelMask
        out.extend_from_slice(subformat);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn validates_waveformatextensible_subformat_guid() {
        let pcm_data: Vec<u8> = [8192i16; 16].iter().flat_map(|s| s.to_le_bytes()).collect();
        let valid_pcm = make_extensible_wav(&KSDATAFORMAT_SUBTYPE_PCM, 1, 16_000, 16, &pcm_data);
        let dec = decode_wav_bytes(&valid_pcm).unwrap();
        assert_eq!(dec.samples.len(), 16);
        assert!((dec.samples[0] - 0.25).abs() < 1e-4);

        let f32_data: Vec<u8> = [0.5f32; 16].iter().flat_map(|s| s.to_le_bytes()).collect();
        let valid_f32 = make_extensible_wav(&KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, 1, 16_000, 32, &f32_data);
        let dec_f32 = decode_wav_bytes(&valid_f32).unwrap();
        assert_eq!(dec_f32.samples.len(), 16);
        assert!((dec_f32.samples[0] - 0.5).abs() < 1e-6);

        // Corrupted GUID tail (bytes 28..40) must be rejected even when prefix is 0x0001.
        let mut bad_tail = KSDATAFORMAT_SUBTYPE_PCM;
        bad_tail[15] ^= 0x01;
        let wav_bad_tail = make_extensible_wav(&bad_tail, 1, 16_000, 16, &pcm_data);
        assert!(decode_wav_bytes(&wav_bad_tail).is_err());

        // Corrupted upper 16 bits of Data1 (bytes 26..28) must also be rejected.
        let mut bad_data1_hi = KSDATAFORMAT_SUBTYPE_PCM;
        bad_data1_hi[2] = 0x01;
        let wav_bad_hi = make_extensible_wav(&bad_data1_hi, 1, 16_000, 16, &pcm_data);
        assert!(decode_wav_bytes(&wav_bad_hi).is_err());

        // Truncated WAVEFORMATEXTENSIBLE fmt chunk (< 40 bytes) must be rejected.
        assert!(decode_wav_bytes(&make_wav(FMT_EXTENSIBLE, 1, 16_000, 16, &pcm_data)).is_err());
    }
}
