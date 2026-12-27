//! Minimal RFC 4648 Base64 decoder (zero external crates).

pub fn decode(input: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(((input.len() / 4) * 3).min(max_bytes));
    let mut vals = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if pad > 0 && b != b'=' {
            return Err("invalid base64: data after padding".into());
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => return Err("invalid base64 character".into()),
        };
        vals[count] = v;
        count += 1;
        if count == 4 {
            if pad > 2 {
                return Err("invalid base64 padding".into());
            }
            let emit = 3 - pad;
            if out.len() + emit > max_bytes {
                return Err(format!("decoded base64 exceeds {} byte limit", max_bytes));
            }
            let n = ((vals[0] as u32) << 18)
                | ((vals[1] as u32) << 12)
                | ((vals[2] as u32) << 6)
                | (vals[3] as u32);
            out.push(((n >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((n >> 8) & 0xFF) as u8);
            }
            if pad == 0 {
                out.push((n & 0xFF) as u8);
            }
            count = 0;
        }
    }

    if count != 0 {
        return Err("truncated base64 input".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_standard_vectors() {
        assert_eq!(decode("", 16).unwrap(), b"");
        assert_eq!(decode("Zg==", 16).unwrap(), b"f");
        assert_eq!(decode("Zm8=", 16).unwrap(), b"fo");
        assert_eq!(decode("Zm9v", 16).unwrap(), b"foo");
        assert_eq!(decode("Zm9v\nYmFy", 16).unwrap(), b"foobar");
    }

    #[test]
    fn enforces_limit_and_validity() {
        assert!(decode("Zm9vYmFy", 4).is_err());
        assert!(decode("Zm9!", 16).is_err());
        assert!(decode("Zm9", 16).is_err());
    }
}
