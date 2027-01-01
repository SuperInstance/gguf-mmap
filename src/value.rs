//! GGUF metadata values (all 13 spec types, nested arrays).

/// One metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// UINT8
    U8(u8),
    /// INT8
    I8(i8),
    /// UINT16
    U16(u16),
    /// INT16
    I16(i16),
    /// UINT32
    U32(u32),
    /// INT32
    I32(i32),
    /// FLOAT32
    F32(f32),
    /// BOOL (strictly 0 or 1 on the wire)
    Bool(bool),
    /// STRING (UTF-8)
    Str(String),
    /// ARRAY (elements may themselves be any [`Value`], including arrays)
    Array(Vec<Value>),
    /// UINT64
    U64(u64),
    /// INT64
    I64(i64),
    /// FLOAT64
    F64(f64),
}

impl Value {
    /// The GGUF wire type code for this value.
    pub fn type_code(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::Str(_) => 8,
            Value::Array(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }

    /// View as `u64` when the value is any unsigned/boolean integer.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U8(v) => Some(*v as u64),
            Value::U16(v) => Some(*v as u64),
            Value::U32(v) => Some(*v as u64),
            Value::U64(v) => Some(*v),
            Value::Bool(v) => Some(*v as u64),
            _ => None,
        }
    }

    /// View as `&str` when the value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// View as `f64` when the value is any float.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            _ => None,
        }
    }

    /// View as slice when the value is an array.
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    /// String arrays (e.g. `tokenizer.ggml.tokens`) as `Vec<&str>`.
    pub fn as_str_vec(&self) -> Option<Vec<&str>> {
        self.as_array()?.iter().map(|v| v.as_str()).collect()
    }
}

impl Value {
    /// Render as a JSON value (hand-rolled, zero dependencies).
    ///
    /// Mirrors [`Display`] but schema-safe: strings are escaped, floats and
    /// integers render as JSON numbers, arrays recurse fully (depth is already
    /// capped by the reader's `MAX_ARRAY_DEPTH`). Non-finite floats render as
    /// `null` (JSON has no NaN/Inf).
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Value::U8(v) => out.push_str(&v.to_string()),
            Value::I8(v) => out.push_str(&v.to_string()),
            Value::U16(v) => out.push_str(&v.to_string()),
            Value::I16(v) => out.push_str(&v.to_string()),
            Value::U32(v) => out.push_str(&v.to_string()),
            Value::I32(v) => out.push_str(&v.to_string()),
            Value::U64(v) => out.push_str(&v.to_string()),
            Value::I64(v) => out.push_str(&v.to_string()),
            Value::F32(v) => write_f64(out, *v as f64),
            Value::F64(v) => write_f64(out, *v),
            Value::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
            Value::Str(s) => write_json_str(out, s),
            Value::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_json(out);
                }
                out.push(']');
            }
        }
    }
}

/// JSON string escaping (control chars as \u00xx, `"` and `\\` escaped).
fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// JSON number for a float; non-finite -> `null`.
fn write_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        out.push_str(&v.to_string());
    } else {
        out.push_str("null");
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::U8(v) => write!(f, "{v}"),
            Value::I8(v) => write!(f, "{v}"),
            Value::U16(v) => write!(f, "{v}"),
            Value::I16(v) => write!(f, "{v}"),
            Value::U32(v) => write!(f, "{v}"),
            Value::I32(v) => write!(f, "{v}"),
            Value::F32(v) => write!(f, "{v}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Array(a) => {
                write!(f, "[")?;
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    if i == 8 {
                        return write!(f, "…({} total)]", a.len());
                    }
                    write!(f, "{v}")?;
                }
                write!(f, "]")
            }
            Value::U64(v) => write!(f, "{v}"),
            Value::I64(v) => write!(f, "{v}"),
            Value::F64(v) => write!(f, "{v}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_json_scalars() {
        assert_eq!(Value::U8(7).to_json(), "7");
        assert_eq!(Value::I64(-42).to_json(), "-42");
        assert_eq!(Value::Bool(true).to_json(), "true");
        assert_eq!(Value::Bool(false).to_json(), "false");
        assert_eq!(Value::F32(3.5).to_json(), "3.5");
        assert_eq!(Value::F64(0.25).to_json(), "0.25");
        assert_eq!(Value::F64(f64::NAN).to_json(), "null");
        assert_eq!(Value::F32(f32::INFINITY).to_json(), "null");
    }

    #[test]
    fn to_json_strings_escape() {
        assert_eq!(Value::Str("plain".into()).to_json(), "\"plain\"");
        assert_eq!(Value::Str("q\"uote".into()).to_json(), "\"q\\\"uote\"");
        assert_eq!(
            Value::Str("back\\slash".into()).to_json(),
            "\"back\\\\slash\""
        );
        assert_eq!(
            Value::Str("tab\there".into()).to_json(),
            "\"tab\\u0009here\""
        );
        assert_eq!(Value::Str("\n".into()).to_json(), "\"\\u000a\"");
    }

    #[test]
    fn to_json_arrays_nested() {
        let v = Value::Array(vec![
            Value::U32(1),
            Value::Str("two".into()),
            Value::Array(vec![Value::Bool(true), Value::I8(-3)]),
        ]);
        assert_eq!(v.to_json(), "[1,\"two\",[true,-3]]");
        assert_eq!(Value::Array(vec![]).to_json(), "[]");
    }
}
